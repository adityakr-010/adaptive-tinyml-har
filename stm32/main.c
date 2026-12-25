#include <stdint.h>
#include <string.h>
#include "../window.h"
#define REG(a) (*(volatile uint32_t*)(a))
#define SR REG(0x40004400)
#define DR REG(0x40004404)
#define CY REG(0xe0001004)

#define RCC_CR      REG(0x40023800)
#define RCC_PLLCFGR REG(0x40023804)
#define RCC_CFGR    REG(0x40023808)
#define RCC_AHB1ENR REG(0x40023830)
#define RCC_APB1ENR REG(0x40023840)
#define PWR_CR      REG(0x40007000)
#define PWR_CSR     REG(0x40007004)
#define FLASH_ACR   REG(0x40023C00)

uint32_t SystemCoreClock=180000000u;
void SystemInit(void){REG(0xe000ed88)|=15u<<20;__asm volatile("dsb;isb");}

static uint32_t clock_init_180mhz(void){
 RCC_CR|=1u;while(!(RCC_CR&2u)){}
 RCC_CFGR&=~3u;while((RCC_CFGR&12u)!=0u){}
 RCC_APB1ENR|=1u<<28;(void)RCC_APB1ENR;
 PWR_CR=(PWR_CR&~(3u<<14))|(3u<<14);
 /* HSI=16MHz, PLLM=8 (2MHz VCO in), PLLN=180 (360MHz VCO), PLLP=2 (180MHz SYSCLK), PLLQ=8, PLLR=2 */
 RCC_PLLCFGR=8u|(180u<<6)|(0u<<16)|(0u<<22)|(8u<<24)|(2u<<28);
 RCC_CR|=1u<<24;while(!(RCC_CR&(1u<<25))){}
 PWR_CR|=1u<<16;while(!(PWR_CSR&(1u<<16))){}
 PWR_CR|=1u<<17;while(!(PWR_CSR&(1u<<17))){}
 /* 5 wait states + prefetch + I-cache + D-cache for 180MHz at 3.3V */
 FLASH_ACR=(1u<<10)|(1u<<9)|(1u<<8)|5u;while((FLASH_ACR&0xFu)!=5u){}
 /* AHB=/1 (180MHz), APB1=/4 (45MHz max), APB2=/2 (90MHz max) */
 RCC_CFGR=(RCC_CFGR&~((0xFu<<4)|(7u<<10)|(7u<<13)))|(5u<<10)|(4u<<13);
 RCC_CFGR=(RCC_CFGR&~3u)|2u;while(((RCC_CFGR>>2)&3u)!=2u){}
 uint32_t pllm=RCC_PLLCFGR&0x3Fu,plln=(RCC_PLLCFGR>>6)&0x1FFu,pllp=(((RCC_PLLCFGR>>16)&3u)+1u)*2u;
 uint32_t sysclk=(((RCC_CFGR>>2)&3u)==2u&&pllm&&pllp)?((16000000u/pllm)*plln)/pllp:16000000u;
 SystemCoreClock=sysclk;
 return sysclk;
}

extern int init_net(void),classify(const float*,int,int,float*,double*,int*);extern unsigned stages[];
static Window w;static int fresh=1;static uint32_t next;
extern uint32_t _ebss,_estack;
volatile uint32_t stack_gap,rx_errors,missed_hops,infer_stack_words,report_stack_words,uart_tx_cycles;
static void tx(char c){while(!(SR&128)){}DR=c;}
static void field(uint32_t v){char s[10];int i=0;tx(',');do{s[i++]='0'+v%10;v/=10;}while(v);while(i)tx(s[--i]);}
static uint32_t crc(const uint8_t*p,int n){uint32_t v=~0u;while(n--){v^=*p++;for(int i=0;i<8;i++)v=(v>>1)^((0-(v&1))&0xedb88320u);}return ~v;}
typedef struct __attribute__((packed)){uint8_t kind;uint32_t seq;double t;float row[40];uint32_t crc;} Packet;
typedef struct{char tag;uint32_t seq,label,margin,cycles,stage[5],buffer;} Reply;
static Reply process(const Packet*p){Reply a={.tag='A',.seq=p->seq};if(crc((const uint8_t*)p,173)!=p->crc){a.tag='C';return a;}
if(p->kind==1){next=p->seq+1;fresh=1;reset_window(&w);return a;}if(p->kind>2||p->seq!=next){a.tag='E';return a;}next++;
if(p->kind==2){reset_window(&w);return a;}float row[40];memcpy(row,p->row,160);uint32_t t=CY;int ready=push_sample(&w,p->t,row);a.buffer=CY-t;if(ready){float raw[12];double post[12];int m;REG(0x40020418)=1;t=CY;int y=classify(w.ring[0],w.next,fresh,raw,post,&m);a.cycles=CY-t;REG(0x40020418)=1u<<16;fresh=0;a.tag=y<0?'F':'P';a.label=y;a.margin=m;memcpy(a.stage,stages,sizeof a.stage);if(a.cycles>SystemCoreClock)missed_hops++;
volatile uint32_t*q=&_ebss;while(q<&_estack&&*q==0x756def31)q++;stack_gap=(uintptr_t)q-(uintptr_t)&_ebss;}return a;}
static void send(Reply a){uint32_t t=CY;tx(a.tag);field(a.seq);if(a.tag=='P'){field(a.label);field(a.margin);field(a.cycles);for(int i=0;i<5;i++)field(a.stage[i]);field(a.buffer);}tx('\n');uart_tx_cycles=CY-t;}
#ifdef WITH_RTOS
#include "FreeRTOS.h"
#include "task.h"
#include "queue.h"
static QueueHandle_t incoming,outgoing;
void USART2_IRQHandler(void){BaseType_t wake=pdFALSE;uint32_t s=SR;uint8_t c=DR;if(s&8)rx_errors++;if((s&32)&&xQueueSendFromISR(incoming,&c,&wake)!=pdPASS)rx_errors++;portYIELD_FROM_ISR(wake);}
static uint8_t get(void){uint8_t c;xQueueReceive(incoming,&c,portMAX_DELAY);return c;}
static void report(void*unused){Reply a;for(;;){xQueueReceive(outgoing,&a,portMAX_DELAY);send(a);report_stack_words=uxTaskGetStackHighWaterMark(NULL);}}
void vApplicationStackOverflowHook(TaskHandle_t t,char*n){(void)t;(void)n;for(;;){}}
#else
static uint8_t get(void){while(!(SR&32)){}return DR;}
#endif
static void run(void*unused){
#ifdef WITH_RTOS
 *((volatile uint8_t*)0xe000e426)=0x60;REG(0xe000e104)=1u<<6;REG(0x4000440c)|=32;
#endif
for(;;){if(get()!=0xa5||get()!=0x5a)continue;Packet p;for(unsigned i=0;i<sizeof p;i++)((uint8_t*)&p)[i]=get();Reply a=process(&p);
#ifdef WITH_RTOS
infer_stack_words=uxTaskGetStackHighWaterMark(NULL);xQueueSend(outgoing,&a,portMAX_DELAY);
#else
send(a);
#endif
}}
int main(void){uintptr_t sp;__asm volatile("mov %0,sp":"=r"(sp));for(volatile uint32_t*q=&_ebss;(uintptr_t)q+128<sp;q++)*q=0x756def31;
uint32_t sysclk=clock_init_180mhz();
RCC_AHB1ENR|=3u;RCC_APB1ENR|=1u<<17;(void)RCC_APB1ENR;REG(0x40020000)=(REG(0x40020000)&~0xf0)|0xa0;REG(0x40020020)=(REG(0x40020020)&~0xff00)|0x7700;REG(0x40020400)=(REG(0x40020400)&~3u)|1;
/* PCLK1 = 45MHz -> BRR = 98 gives 459,184 baud (-0.35% vs 460,800) */
REG(0x40004408)=98;REG(0x4000440c)=0x200c;REG(0xe000edfc)|=1u<<24;REG(0xe0001000)|=1;int n=init_net();tx(n<0?'F':'R');field(n);field(sysclk);tx('\n');if(n<0)for(;;){}
#ifdef WITH_RTOS
static StaticQueue_t q1,q2;static uint8_t bytes[256],replies[4*sizeof(Reply)];static StaticTask_t t1,t2;static StackType_t s1[1536],s2[256];
incoming=xQueueCreateStatic(256,1,bytes,&q1);outgoing=xQueueCreateStatic(4,sizeof(Reply),replies,&q2);xTaskCreateStatic(run,"infer",1536,0,3,s1,&t1);xTaskCreateStatic(report,"tx",256,0,2,s2,&t2);vTaskStartScheduler();
#else
run(0);
#endif
for(;;){}}
void*_sbrk(int n){(void)n;return (void*)-1;}
