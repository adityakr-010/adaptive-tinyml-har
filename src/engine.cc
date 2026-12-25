#include "pipeline.h"
#include <cmath>
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/micro/micro_mutable_op_resolver.h"
extern const unsigned char model_data[];
extern "C" void update_full(const float*,int,float*);
#ifdef BOARD
#define CLOCK (*(volatile unsigned*)0xe0001004)
#else
#define CLOCK 0u
#endif
#ifndef MODE
#define MODE 3
#endif
alignas(16) static unsigned char arena[12288];
static tflite::MicroInterpreter* net;
static float state[768],v[192];
static double prior[12];
extern "C" {unsigned stages[5];}
extern "C" int init_net(){
#if MODE==0
 return 0;
#else
 static tflite::MicroMutableOpResolver<10> ops;
 ops.AddAdd();ops.AddMul();ops.AddConv2D();ops.AddFullyConnected();ops.AddShape();ops.AddPack();ops.AddReshape();ops.AddStridedSlice();ops.AddBatchToSpaceNd();ops.AddSpaceToBatchNd();
 static tflite::MicroInterpreter instance(tflite::GetModel(model_data),ops,arena,sizeof arena);
 net=&instance;return net->AllocateTensors()==kTfLiteOk?(int)net->arena_used_bytes():-1;
#endif
}
extern "C" int classify(const float*x,int start,int reset,float*p,double*f,int*margin){
 unsigned t=CLOCK;
#if MODE==1 || MODE==2
 features_ring_cached(x,start,reset,2,v);
#else
 features_ring_cached(x,start,reset,0,v);
#endif
 stages[0]=CLOCK-t;t=CLOCK;
#if MODE==1
 update_full(v,reset,state);*margin=0;
#else
 *margin=route(v,reset,state,p);
#endif
 stages[1]=CLOCK-t;stages[2]=stages[3]=0;
#if MODE!=0
 if(MODE==1||*margin<41){
  t=CLOCK;
#if MODE==3
  features_ring_cached(x,start,reset,1,v);
#endif
  if(MODE!=1)fallback_input(v,state);
  stages[2]=CLOCK-t;t=CLOCK;
  auto in=net->input(0);
  const float inv_s=1.0f/in->params.scale;
  const float zp=in->params.zero_point;
  int8_t* dst=in->data.int8;
  for(int i=0;i<768;i++)dst[i]=(int8_t)fminf(127.0f,fmaxf(-128.0f,nearbyintf(state[i]*inv_s+zp)));
  if(net->Invoke()!=kTfLiteOk)return -1;
  auto out=net->output(0);
  const int8_t* src=out->data.int8;
  float mx=-128.0f,sum=0.0f;
  for(int i=0;i<12;i++)if((float)src[i]>mx)mx=(float)src[i];
  const float os=out->params.scale;
  for(int i=0;i<12;i++){p[i]=expf(((float)src[i]-mx)*os);sum+=p[i];}
  const float inv_sum=1.0f/sum;
  for(int i=0;i<12;i++)p[i]*=inv_sum;
  stages[3]=CLOCK-t;
 }
#endif
 t=CLOCK;double total=0;int best=0;
 for(int i=0;i<12;i++){prior[i]=p[i]*(.9*(reset?1./12:prior[i])+.1/12);total+=prior[i];if(prior[i]>prior[best])best=i;}
 double inv_tot=1.0/fmax(total,1e-30);
 for(int i=0;i<12;i++)f[i]=prior[i]*=inv_tot;
 stages[4]=CLOCK-t;return best;
}
