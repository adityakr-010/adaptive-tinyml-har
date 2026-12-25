#include "window.h"
#include <math.h>
#include <string.h>
void reset_window(Window*w){memset(w,0,sizeof *w);}
bool push_sample(Window*w,double t,const float row[40]){
 if(!isfinite(t))return false;
 if(w->count&&fabs(t-w->time-.01)>.001)reset_window(w);
 for(int k=0;k<40;k++){
  float v=row[k];if(isnan(v)){if(w->missing[k]<101)++w->missing[k];v=w->missing[k]<=100?w->last[k]:0;}
  else{w->last[k]=v;w->missing[k]=0;}
  w->ring[w->next][k]=v;
 }
 w->next=(w->next+1)%200;w->time=t;
 if(w->count<200)++w->count;
 return w->count==200 && w->next%100==0;
}
