/* Input records: one reset byte and 200x40 little-endian float32 values. */
#include "pipeline.h"
#include <stdio.h>
#include <stdint.h>
int main(void){
 static float x[8000],v[192],s[768],p[12];uint8_t reset;
 while(fread(&reset,1,1,stdin)==1){
  if(fread(x,sizeof(float),8000,stdin)!=8000)return 2;
  features(x,0,v);int margin=route(v,reset,s,p);
  if(margin<41){features(x,1,v);fallback_input(v,s);}
  printf("%d %d\n",margin,margin<41);
 }
 return ferror(stdin)!=0;
}
