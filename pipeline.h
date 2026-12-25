#pragma once
#ifdef __cplusplus
extern "C" {
#endif
void features_ring(const float *samples,int oldest,int expensive,float *features192);
void features_ring_cached(const float *samples,int oldest,int reset,int expensive,float *features192);
void features(const float *chronological,int expensive,float *features192);
int route(const float *features192,int reset,float *ema768,float *prob12);
void fallback_input(const float *features192,float *ema768);
#ifdef __cplusplus
}
#endif
