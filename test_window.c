#include "window.h"
#include <assert.h>
#include <math.h>
int main(void){static Window w; float v[40]={7};for(int j=0;j<400;j++){if(j)v[0]=NAN;assert(push_sample(&w,j*.01,v)==(j==199||j==299||j==399));assert(w.ring[j%200][0]==(j<=100?7:0));}assert(!push_sample(&w,12,v));assert(w.count==1);}
