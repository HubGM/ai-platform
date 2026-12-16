#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <math.h>
#include <time.h>
#include <omp.h>
#include <unistd.h>

static double now(void) {
    struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}
static double wall(void) {
    struct timespec ts; clock_gettime(CLOCK_REALTIME, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}
static int cmp(const void *aa,const void *bb) {
    double a=*(double*)aa,b=*(double*)bb;return (a>b)-(a<b);
}
int main(int argc,char**argv) {
    const size_t n = argc>1 ? strtoull(argv[1],NULL,10) : ((size_t)1<<27);
    const int rounds=12,discard=2;
    double *a=NULL,*b=NULL,*c=NULL;
    if (posix_memalign((void**)&a,4096,n*sizeof(double)) ||
        posix_memalign((void**)&b,4096,n*sizeof(double)) ||
        posix_memalign((void**)&c,4096,n*sizeof(double))) {
        fprintf(stderr,"allocation failed\n"); return 2;
    }
    #pragma omp parallel for schedule(static)
    for(size_t i=0;i<n;i++) {a[i]=1.;b[i]=2.;c[i]=0.;}
    if(argc>2) {
        double target=strtod(argv[2],NULL);
        while(wall()<target) usleep(1000);
    }
    double begin=wall();
    double times[4][12];
    for(int r=0;r<rounds;r++) {
        double t=now();
        #pragma omp parallel for schedule(static)
        for(size_t i=0;i<n;i++) c[i]=a[i];
        times[0][r]=now()-t;t=now();
        #pragma omp parallel for schedule(static)
        for(size_t i=0;i<n;i++) b[i]=3.*c[i];
        times[1][r]=now()-t;t=now();
        #pragma omp parallel for schedule(static)
        for(size_t i=0;i<n;i++) c[i]=a[i]+b[i];
        times[2][r]=now()-t;t=now();
        #pragma omp parallel for schedule(static)
        for(size_t i=0;i<n;i++) a[i]=b[i]+3.*c[i];
        times[3][r]=now()-t;
    }
    double end=wall();
    double ea=1.,eb=2.,ec=0.;
    for(int r=0;r<rounds;r++) {ec=ea;eb=3.*ec;ec=ea+eb;ea=eb+3.*ec;}
    uint64_t bad=0; double max_relative_error=0.;
    #pragma omp parallel for schedule(static) reduction(+:bad) reduction(max:max_relative_error)
    for(size_t i=0;i<n;i++) {
        double e=fmax(fmax(fabs(a[i]-ea)/fabs(ea),fabs(b[i]-eb)/fabs(eb)),fabs(c[i]-ec)/fabs(ec));
        if(!isfinite(a[i])||!isfinite(b[i])||!isfinite(c[i])||e>1e-12)bad++;
        if(e>max_relative_error)max_relative_error=e;
    }
    const char* names[]={"copy","scale","add","triad"};
    printf("{\"elements_per_array\":%zu,\"array_count\":3,\"allocated_bytes\":%zu,\"threads\":%d,\"rounds\":%d,\"discarded_warmup_rounds\":%d,\"begin_epoch\":%.6f,\"end_epoch\":%.6f,\"bad_elements\":%llu,\"max_relative_error\":%.17g,\"metrics\":{",n,3*n*sizeof(double),omp_get_max_threads(),rounds,discard,begin,end,(unsigned long long)bad,max_relative_error);
    for(int k=0;k<4;k++) {
        double sorted[10];for(int r=discard;r<rounds;r++)sorted[r-discard]=times[k][r];
        qsort(sorted,rounds-discard,sizeof(double),cmp);
        double median=(sorted[4]+sorted[5])/2.;
        double bytes=(k<2?2.:3.)*n*sizeof(double);
        printf("%s\"%s\":{\"bytes_per_iteration\":%.0f,\"median_seconds\":%.9f,\"best_seconds\":%.9f,\"median_GB_s\":%.6f,\"best_GB_s\":%.6f,\"raw_seconds\":[",k?",":"",names[k],bytes,median,sorted[0],bytes/median/1e9,bytes/sorted[0]/1e9);
        for(int r=0;r<rounds;r++)printf("%s%.9f",r?",":"",times[k][r]);
        printf("]}");
    }
    printf("}}\n");
    free(a);free(b);free(c);return bad?3:0;
}
