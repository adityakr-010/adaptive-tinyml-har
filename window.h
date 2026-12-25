#include <stdbool.h>
#include <stdint.h>
/* Obtain the chronological window as two spans, without copying 32 kB. */
typedef struct {float ring[200][40],last[40]; unsigned missing[40],next,count; double time;} Window;
void reset_window(Window *w);
bool push_sample(Window *w,double t,const float row[40]);
