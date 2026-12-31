#include "backend.hpp"

namespace instantmap {
struct Matcher : Device {
    Pipeline roots,tile,accept,count;
    Buffer bank=nil;
    Buffer workspace=nil;
    Buffer unused=nil;
    uint32_t pitch=0, images=0;
    // Only whole all-zero blocks at the tail can be skipped. Keep internal
    // gaps and partial tiles in their original positions for the tie rule.
    uint16_t active[4096]={};
    static uint16_t extent(const uint8_t *d,uint32_t k) {
        static const uint8_t blank[32*128]={};
        while(k && !memcmp(d+size_t(k-32)*128,blank,sizeof(blank))) k-=32;
        return uint16_t(k);
    }
    explicit Matcher(const char *path):Device(path) {
        auto lib=compile("matcher.metal");
        roots=pipeline(lib,"rootsift");
        tile=pipeline(lib,"tile_scores");
        accept=pipeline(lib,"accept_matches");
        count=pipeline(lib,"count_matches");
        unused=buffer(8);
    }

    void set(const uint8_t *descriptors,uint32_t n,uint32_t k) {
        require(descriptors && n>=2 && n<=4096 && k>=32 && k<=8192 && k%32==0,
                "Invalid descriptor bank dimensions");
        size_t rows=size_t(n)*k;
        // Limit staging memory independently of the total bank size.
        Buffer next=buffer(rows*256);
        const size_t chunk=65536;
        Buffer src=buffer(std::min(rows,chunk)*128);
        for(size_t i=0;i<rows;i+=chunk) @autoreleasepool {
            size_t r=std::min(chunk,rows-i);
            memcpy(src.contents,descriptors+i*128,r*128);
            auto cmd=command();
            auto e=kernel(cmd,roots,{src});
            [e setBuffer:next offset:i*256 atIndex:1];
            dispatch(e,MTLSizeMake(r/4,1,1),128);
            finish(cmd);
        }
        for(uint32_t i=0;i<n;++i)
            active[i]=extent(descriptors+size_t(i)*k*128,k);
        bank=next; pitch=k; images=n;
    }
    // Append or replace one dense slot. A logical tracking slot can have a
    // large index even on the first frame, so grow only for resident images.
    void slot(const uint8_t *descriptors,uint32_t index,uint32_t k) {
        require(descriptors && index<=images && index<4096 && k>=32 && k<=8192 &&
                k%32==0 && (!bank || pitch==k),"Invalid streaming slot");
        size_t stride=size_t(k)*256, offset=index*stride;
        if(!bank || bank.length<offset+stride) {
            size_t slots=std::min(4096u,std::max(8u,images+images/2+1));
            Buffer next=buffer(slots*stride);
            if(bank)memcpy(next.contents,bank.contents,images*stride);
            bank=next;
        }
        Buffer src=buffer(size_t(k)*128);
        memcpy(src.contents,descriptors,size_t(k)*128);
        auto cmd=command();
        auto e=kernel(cmd,roots,{src});
        [e setBuffer:bank offset:offset atIndex:1];
        dispatch(e,MTLSizeMake(k/4,1,1),128);
        finish(cmd);
        active[index]=extent(descriptors,k);
        pitch=k; images=std::max(images,index+1);
    }
    void match(const int32_t *pairs,int num,int width,float ratio,bool coarse,int32_t *out,
               uint32_t *winners=nullptr) {
        require(bank && pairs && out && num>0 && num<=8388608 && width>=32 && width%32==0 &&
                uint32_t(width)<=pitch && ratio>0 && ratio<1, "Invalid matching parameters");
        // Image indices and extents fit in ushort4, the same bytes per
        // pair as the two original 32-bit indices. Pitch and output stay dense.
        Buffer ids=buffer(size_t(num)*8);
        auto table=static_cast<uint16_t *>(ids.contents);
        for(int i=0;i<num;++i) {
            uint32_t a=pairs[2*i], b=pairs[2*i+1];
            require(a<images && b<images, "Image index out of bounds");
            table[4*i]=uint16_t(a);
            table[4*i+1]=uint16_t(b);
            table[4*i+2]=std::min(active[a],uint16_t(width));
            table[4*i+3]=std::min(active[b],uint16_t(width));
        }
        // Up to 64 MiB for the two winners in each 32-column block.
        const int cap=std::min({num,1024,(64<<20)/(width*(width/32)*8)});
        // Serialized bank access and finish(cmd) make this safe to reuse.
        // Bound retained scratch to two full 6144-wide phone pairs.
        size_t bytes=size_t(cap)*width*(width/32)*8;
        if(bytes<=(18u<<20) && workspace.length<bytes) {
            workspace=nil;
            workspace=buffer(bytes,false);
        }
        Buffer partial=workspace.length>=bytes ? workspace : buffer(bytes,false);
        // Encode consecutive batches into one command buffer. The tile
        // scratch stays bounded. Only the final results need distinct ranges.
        const int window=std::min(num,cap*4);
        Buffer best=buffer(size_t(coarse ? cap : window)*width*4,!coarse);
        Buffer counts=coarse ? buffer(window*4) : nil;
        constexpr size_t rowBytes=3072*8;
        require(!winners || (!coarse && (width==3072 || width==6144)), "Invalid prefix width");
        Buffer top=winners ? buffer(size_t(window)*rowBytes) : unused;
        for(int first=0;first<num;first+=window) @autoreleasepool {
            const int last=std::min(num,first+window);
            auto cmd=command();
            if(!coarse)zero(cmd,best);
            if(winners) {
                if(width==3072) zero(cmd,top);
                else memcpy(top.contents,winners+size_t(first)*6144,size_t(last-first)*rowBytes);
            }
            for(int i=first;i<last;i+=cap) {
                int batch=std::min(last-i,cap);
                struct {uint32_t pitch,width,offset; float ratio2; uint32_t prefix;}
                    params{pitch,uint32_t(width),uint32_t(i),ratio*ratio,uint32_t(winners!=nullptr)};
                uint32_t rows=0,cols=0;
                for(int j=i;j<i+batch;++j) {
                    rows=std::max(rows,uint32_t(table[4*j+2]));
                    cols=std::max(cols,uint32_t(table[4*j+3]));
                }
                if(coarse)zero(cmd,best);
                if(rows && cols) {
                    auto e=kernel(cmd,tile,{bank,ids,partial});
                    [e setBytes:&params length:sizeof(params) atIndex:3];
                    dispatch(e,MTLSizeMake(cols/32,divUp(rows,128),batch),128);
                    e=kernel(cmd,accept,{partial,best});
                    if(!coarse && i>first)[e setBuffer:best offset:size_t(i-first)*width*4 atIndex:1];
                    [e setBytes:&params length:sizeof(params) atIndex:2];
                    [e setBuffer:ids offset:0 atIndex:3];
                    [e setBuffer:top offset:winners ? size_t(i-first)*rowBytes : 0 atIndex:4];
                    dispatch(e,MTLSizeMake(batch*width/4,1,1),128);
                }
                if(coarse) {
                    auto e=kernel(cmd,count,{best,counts});
                    if(i>first)[e setBuffer:counts offset:size_t(i-first)*4 atIndex:1];
                    [e setBytes:&params length:sizeof(params) atIndex:2];
                    dispatch(e,MTLSizeMake(batch,1,1),32);
                }
            }
            finish(cmd);
            if(winners && width==3072)
                memcpy(winners+size_t(first)*6144,top.contents,size_t(last-first)*rowBytes);
            if(coarse) memcpy(out+first,counts.contents,size_t(last-first)*4);
            else memcpy(out+size_t(first)*width,best.contents,size_t(last-first)*width*4);
        }
    }
};
}

using namespace instantmap;
extern "C" {
const char *im_error() {return error_text.c_str();}
int im_create(const char *folder,Matcher **out) {
    return protect([&]{*out=new Matcher(folder);});
}
const char *im_name(Matcher *m) {return m->gpu.name.UTF8String;}
void im_destroy(Matcher *m) {@autoreleasepool {delete m;}}
int im_bank(Matcher *m,const uint8_t *d,int n,int k) {
    return protect([&]{m->set(d,n,k);});
}
int im_slot(Matcher *m,const uint8_t *d,int index,int k) {
    return protect([&]{m->slot(d,index,k);});
}
int im_read_bank(Matcher *m,void *out,size_t size) {
    return protect([&]{
        require(m->bank && size==size_t(m->images)*m->pitch*256 && out,"Invalid root buffer size");
        memcpy(out,m->bank.contents,size);
    });
}
int im_match(Matcher *m,const int32_t *pairs,int n,int width,float ratio,int coarse,int32_t *out) {
    return protect([&]{m->match(pairs,n,width,ratio,coarse!=0,out);});
}
int im_match_prefix(Matcher *m,const int32_t *pairs,int n,int width,float ratio,int32_t *out,uint32_t *top) {
    return protect([&]{m->match(pairs,n,width,ratio,false,out,top);});
}
}
