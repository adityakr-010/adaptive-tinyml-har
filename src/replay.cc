#include <cstdio>
extern "C" int init_net(),classify(const float*,int,int,float*,double*,int*);
int main(){int used=init_net();fprintf(stderr,"arena=%d\n",used);if(used<0)return 1;static float x[8000],p[12];double f[12];unsigned char reset;int m;
while(fread(&reset,1,1,stdin)==1){if(fread(x,4,8000,stdin)!=8000)return 2;int y=classify(x,0,reset,p,f,&m);if(y<0)return 3;fwrite(&m,4,1,stdout);fwrite(&y,4,1,stdout);fwrite(p,4,12,stdout);fwrite(f,8,12,stdout);}return ferror(stdin);}
