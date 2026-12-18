// Each warp builds a depth-ordered list for one 8x8 pixel tile.
extern "C" __global__ void bin_tiles(const float *p, const float2 *radius,
                                      int n, int *bins) {
    const int lane = threadIdx.x;
    const float x = 8 * blockIdx.x, y = 8 * blockIdx.y;
    int *items = bins + (blockIdx.y * gridDim.x + blockIdx.x) * (n+1);
    int count = 0;
    for (int start=0; start<n; start+=32) {
        int i = start + lane;
        bool hit = false;
        if (i < n) {
            float2 r = radius[i];
            float dx = p[9*i] - x, dy = p[9*i+1] - y;
            hit = r.x > 0 && dx >= -r.x && dx <= 8+r.x && dy >= -r.y && dy <= 8+r.y;
        }
        unsigned mask = __ballot_sync(0xffffffffu, hit);
        if (hit) items[1+count+__popc(mask & ((1u<<lane)-1u))] = i;
        count += __popc(mask);
    }
    if (!lane) items[0] = count;
}

// Replay the same sorted contributions in backward. The unconsumed
// portion of the final pixel gives the premultiplied color behind a splat.
extern "C" __global__ void composite(const float *p, const int *bins, int n,
    int w, int h, const float *bg, float3 *image, const float3 *up, float *grad) {
    int x = blockIdx.x * 8 + threadIdx.x, y = blockIdx.y * 8 + threadIdx.y;
    if (x >= w || y >= h) return;
    int pixel = y*w+x;
    const int *items = bins + (blockIdx.y * gridDim.x + blockIdx.x) * (n+1);
    float3 rgb = make_float3(0,0,0), d = rgb;
    if (grad) { rgb = image[pixel]; d = up[pixel]; }
    float t = 1;
    for (int k=1; k<=items[0] && t>1e-6f; k++) {
        int i = 9 * items[k];
        const float *s = p+i;
        float dx=x+.5f-s[0], dy=y+.5f-s[1];
        float q=s[2]*dx*dx+2*s[3]*dx*dy+s[4]*dy*dy;
        if (q>9) continue;
        float kernel=__expf(-.5f*fmaxf(0,q)), a=fminf(.99f,s[5]*kernel);
        float weight = t*a;
        if (!grad) {
            rgb.x+=weight*s[6]; rgb.y+=weight*s[7]; rgb.z+=weight*s[8];
        } else {
            rgb.x-=weight*s[6]; rgb.y-=weight*s[7]; rgb.z-=weight*s[8];
            float *g=grad+i;
            atomicAdd(g+6,weight*d.x);
            atomicAdd(g+7,weight*d.y);
            atomicAdd(g+8,weight*d.z);
            if (a<.99f) {
                float da=t*(d.x*s[6]+d.y*s[7]+d.z*s[8])-
                         (d.x*rgb.x+d.y*rgb.y+d.z*rgb.z)/(1-a);
                atomicAdd(g+5,da*kernel);
                float f=q>=0 ? da*a : 0;
                atomicAdd(g,  f*(s[2]*dx+s[3]*dy));
                atomicAdd(g+1,f*(s[3]*dx+s[4]*dy));
                atomicAdd(g+2,-.5f*f*dx*dx);
                atomicAdd(g+3,-f*dx*dy);
                atomicAdd(g+4,-.5f*f*dy*dy);
            }
        }
        t *= 1-a;
    }
    if (!grad) image[pixel]=make_float3(rgb.x+t*bg[0],rgb.y+t*bg[1],rgb.z+t*bg[2]);
}
