#pragma once

// Adapted from ExtractSiftDescriptorsCONSTNew in vendor/cudaSiftD.cu.
// The original license is also provided in vendor/LICENSE.
/*
MIT License

Copyright (c) 2017 Mårten Björkman

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
*/

// Include after vendor/cudaSiftH.cu in the same translation unit.
// The caller keeps the five low-pass images and their textures alive through
// execution. obj[0] is the full-resolution image, obj[4] the coarsest one.
struct Textures { cudaTextureObject_t obj[5]; };

// Launch with grid(k), block(16,8). rank is a permutation ordered by the
// score using full-resolution scale. Coordinates in points are still local
// to each octave until this kernel writes them back for the original gather.
__global__ void selected_descriptors(SiftPoint *points, const int *rank, Textures tex, int k)
{
  // Match ExtractSift's final readback, excluding secondary orientations
  // generated only in the last octave.
  const int count = min(d_PointCounter[10], static_cast<unsigned int>(d_MaxNumPoints));
  const int selected = blockIdx.x;
  if (selected >= k || selected >= count)
    return;
  const int bx = rank[selected];
  const float subsampling = points[bx].subsampling; // 1, 2, 4, 8, or 16
  const int level = __ffs(static_cast<int>(subsampling)) - 1;
  const cudaTextureObject_t texObj = tex.obj[level];

  __shared__ float gauss[16];
  __shared__ float buffer[128];
  __shared__ float sums[4], second_sums[4];

  const int tx = threadIdx.x;
  const int ty = threadIdx.y;
  const int idx = ty*16 + tx;
  if (ty==0)
    gauss[tx] = __expf(-(tx-7.5f)*(tx-7.5f)/128.0f);

  buffer[idx] = 0.0f;
  __syncthreads();

  // Compute angles and gradients
  float theta = 2.0f*3.1415f/360.0f*points[bx].orientation;
  float sina = __sinf(theta);           // cosa -sina
  float cosa = __cosf(theta);           // sina  cosa
  float scale = 12.0f/16.0f*points[bx].scale;
  float ssina = scale*sina;
  float scosa = scale*cosa;

  for (int y=ty;y<16;y+=8) {
    float xpos = points[bx].xpos + (tx-7.5f)*scosa - (y-7.5f)*ssina + 0.5f;
    float ypos = points[bx].ypos + (tx-7.5f)*ssina + (y-7.5f)*scosa + 0.5f;
    float dx = tex2D<float>(texObj, xpos+cosa, ypos+sina) -
      tex2D<float>(texObj, xpos-cosa, ypos-sina);
    float dy = tex2D<float>(texObj, xpos-sina, ypos+cosa) -
      tex2D<float>(texObj, xpos+sina, ypos-cosa);
    float grad = gauss[y]*gauss[tx] * __fsqrt_rn(dx*dx + dy*dy);
    float angf = 4.0f/3.1415f*FastAtan2(dy, dx) + 4.0f;

    int hori = (tx + 2)/4 - 1;      // Convert from (tx,y,angle) to bins
    float horf = (tx - 1.5f)/4.0f - hori;
    float ihorf = 1.0f - horf;
    int veri = (y + 2)/4 - 1;
    float verf = (y - 1.5f)/4.0f - veri;
    float iverf = 1.0f - verf;
    int angi = angf;
    int angp = (angi<7 ? angi+1 : 0);
    angf -= angi;
    float iangf = 1.0f - angf;

    int hist = 8*(4*veri + hori);   // Each gradient measure is interpolated
    int p1 = angi + hist;           // in angles, xpos and ypos -> 8 stores
    int p2 = angp + hist;
    if (tx>=2) {
      float grad1 = ihorf*grad;
      if (y>=2) {   // Upper left
        float grad2 = iverf*grad1;
        atomicAdd(buffer + p1, iangf*grad2);
        atomicAdd(buffer + p2,  angf*grad2);
      }
      if (y<=13) {  // Lower left
        float grad2 = verf*grad1;
        atomicAdd(buffer + p1+32, iangf*grad2);
        atomicAdd(buffer + p2+32,  angf*grad2);
      }
    }
    if (tx<=13) {
      float grad1 = horf*grad;
      if (y>=2) {    // Upper right
        float grad2 = iverf*grad1;
        atomicAdd(buffer + p1+8, iangf*grad2);
        atomicAdd(buffer + p2+8,  angf*grad2);
      }
      if (y<=13) {   // Lower right
        float grad2 = verf*grad1;
        atomicAdd(buffer + p1+40, iangf*grad2);
        atomicAdd(buffer + p2+40,  angf*grad2);
      }
    }
  }
  __syncthreads();

  // Normalize twice and suppress peaks first time
  float sum = buffer[idx]*buffer[idx];
  for (int i=16;i>0;i/=2)
    sum += ShiftDown(sum, i);
  if ((idx&31)==0)
    sums[idx/32] = sum;
  __syncthreads();
  float tsum1 = sums[0] + sums[1] + sums[2] + sums[3];
  tsum1 = min(buffer[idx] * rsqrtf(tsum1), 0.2f);

  // Avoid overwriting the first reduction while another warp is reading it.
  sum = tsum1*tsum1;
  for (int i=16;i>0;i/=2)
    sum += ShiftDown(sum, i);
  if ((idx&31)==0)
    second_sums[idx/32] = sum;
  __syncthreads();

  float tsum2 = second_sums[0] + second_sums[1] + second_sums[2] + second_sums[3];
  float *desc = points[bx].data;
  desc[idx] = tsum1 * rsqrtf(tsum2);
  if (idx==0) {
    points[bx].xpos *= subsampling;
    points[bx].ypos *= subsampling;
    points[bx].scale *= subsampling;
  }
}
