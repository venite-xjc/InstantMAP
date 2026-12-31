"""Independent per-pixel CUDA arithmetic reference for isolated centered SH0 splats.
The CPU derives the filtered opacity and conic from unprojected parameters.
No Metal shader intermediates are used other than dL/dRGB from the loss.
"""
import numpy as np

def half(x):
    return np.asarray(x).astype('f2').astype('f8')

def row_pairs(values):
    # bucketBlendPixel2 uses half2 accumulators reset at each eight-row tile.
    # The two entries hold sums over rows 0,2,4,6 and 1,3,5,7 separately.
    height = len(values)
    padded = np.zeros(((height + 7)//8, 8) + values.shape[1:], dtype='d')
    padded.reshape((-1,) + values.shape[1:])[:height] = values
    state = np.zeros_like(padded[:, :2])
    for pair in range(0, 8, 2):
        state = half(state + padded[:, pair:pair+2])
    return state

def centered(xyz, w, h, focal):
    # Equal log-scales, centers on the optical axis, identity camera.
    assert np.all(xyz[:,:2]==0) and np.all(xyz[:,4]==xyz[:,5])
    var=(focal*np.exp(xyz[:,4].astype('d'))/xyz[:,2])**2
    q=half((.5/np.log(2))/(var+.1))
    opacity=half(var/(var+.1)/(1+np.exp(-xyz[:,3].astype('d'))))
    colors=half(np.maximum(0.,.5+.282094791773878*xyz[:,12:15].astype('d')))
    return q,half(np.log2(np.minimum(opacity,255/256))),colors

def reference(model,w,h,focal,dl=None,only_center=False):
    # CUDA storeRows, splat2Alpha and blendChunk, using binary64 between
    # explicit binary16 rounding points. One tile, including partial edges.
    assert w<=16 and h<=8 or only_center
    q,logs,colors=centered(model,w,h,focal)
    center=np.array([(w-1.)/2,(h-1.)/2])
    if only_center:
        assert w%2 and h%2
        X,Y=np.array([[int(center[0])]]),np.array([[int(center[1])]])
    else:Y,X=np.mgrid[:h,:w]
    shape=Y.shape
    refx=(X//16)*16+8
    dx=X-center[0]
    dy=Y-center[1]
    local=np.zeros((*shape,3))
    total=local.copy()
    T=np.full(shape,128.)
    last=np.zeros(shape,int)
    states=[]
    for i,(a,o,c) in enumerate(zip(q,logs,colors)):
        if i and i%64==0:
            total+=local
            local.fill(0.)
            states.append((T.copy(),half(total)))
        stride=4 if (i//16+1)*16<=len(q) else 2
        if i%stride==0:active=T>128/8192
        slope=np.sqrt(a)
        u=half(half(slope)*(X-refx)+half(slope*(refx-center[0])))
        peak=half(o-a*dy**2)
        power=half(peak-u*u)
        use=active & (power>=-8.)
        weight=half(T*np.where(use,half(np.exp2(power)),0.))
        local=half(local+weight[...,None]*c)
        T=half(T-weight)
        last[use]=i+1
    rgb=half((total+local)/128.)
    pred=np.concatenate([rgb,T[...,None]/128],axis=2)
    if dl is None:return pred
    assert not only_center
    # CUDA backward uses its own quadratic expansion and reconstructs
    # transmittance in reverse from the last contributor or the next bucket.
    grad=np.zeros((len(q),11))
    scale=2**max(0,(w*h).bit_length()-1-8)
    g=half(dl*scale)
    unit=1./(128*scale)
    def dot(v,init):
        x=init
        for k in range(3):
            x=half(x+g[:,:,k]*v[...,k])
        return x
    for base in range(0,len(q),64):
        top=min(base+64,len(q))
        behind=last>top
        tr=T.copy()
        rest=np.zeros_like(rgb)
        if top<len(q):
            exit_t,prefix=states[base//64]
            tr[behind]=exit_t[behind]
            rest[behind]=half(half(rgb[behind]*128-prefix[behind])*half(1./tr[behind,None]))
        rec=dot(rest,np.zeros(shape))
        for j in reversed(range(base,top)):
            a=q[j]
            power=half(logs[j]-a*(dx**2+dy**2))
            alpha=np.where((last>j)&(power>=-8),half(np.exp2(power)),0.)
            tr=np.minimum(128.,half(tr*half(1./half(1.-alpha))))
            weight=half(tr*alpha)
            delta=dot(colors[j],-rec)
            rec=half(rec+alpha*delta)
            dp=half(weight*delta)
            # Independent moment reduction from the CUDA warp formula. Retain
            # binary64 between half2 rounding points, including column sums.
            mass, first, second = [row_pairs(dp * Y**power).sum((0,1)) for power in range(3)]
            column = dx[0]
            y0 = -center[1]
            sx = (column*mass).sum()
            sy = y0*mass.sum()+first.sum()
            xy = y0*sx+(column*first).sum()
            yy = y0*(sy+first.sum())+second.sum()
            ax = row_pairs(abs(dp)*abs(half(a*dx))).sum()
            ay = row_pairs(abs(dp)*abs(half(half(a*y0)+a*Y))).sum()
            grad[j,:4]=np.log(2.)*unit*np.array([w*a*sx,h*a*sy,w*ax,h*ay])
            grad[j,4:7]=-.5*unit*np.array([(column**2*mass).sum(),xy,yy])
            grad[j,7]=unit*mass.sum()*np.exp2(-logs[j])
            grad[j,8:11]=row_pairs(half(weight[...,None]*g)).sum((0,1,2))*unit
    return pred,grad
