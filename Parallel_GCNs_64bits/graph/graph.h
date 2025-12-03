#ifndef GRAPH_H
#define GRAPH_H
#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include <sys/time.h>
#include <float.h>
#include <limits.h>
#include <sys/stat.h> 
#include <errno.h>
#include <unistd.h>
#include <pthread.h>
#include <stdbool.h>

#include <fcntl.h>
#include <errno.h>
#include <stdint.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <sched.h>
#include <sys/syscall.h>
#include <linux/perf_event.h>
#include <asm/unistd.h>
#include <sys/ioctl.h>


#define TAILLE_MAX 100000
#define THRESHOLD 0.8
#define NUM_LAYERS 3
#define BLOCK_SIZE 64 
#define CF 8
#define NUM_THREADS 4

// RAPL MSR addresses for Intel CPUs
#define MSR_RAPL_POWER_UNIT        0x606
#define MSR_PKG_ENERGY_STATUS      0x611
#define MSR_DRAM_ENERGY_STATUS     0x619


typedef struct {
    int src;
    int dest;
} Edge;

typedef struct {
    int num_node;
    int num_features;
    double* features;
} Node;

typedef struct {
    Edge* edges;
    Node* nodes;
    int number_of_nodes;
    int number_of_edges;
} Graph;

typedef struct {
    Graph* graph;
    double threshold;
    int startNode;
    int endNode;
    pthread_mutex_t* edgeLock; // Mutex pour éviter des conflits lors de l'ajout d'arêtes
} GraphThreadData;


// Structure for cache performance metrics
typedef struct {
    long long cache_references;
    long long cache_misses;
    double cache_miss_ratio;
} CacheMetrics;

// CPU vendor detection
#define VENDOR_INTEL 0
#define VENDOR_AMD 1
#define VENDOR_UNKNOWN 2


int numberOfLines(const char* file);
void initGraph(Graph* graph, int max_nodes);
void addNode(Graph* graph, double* features, int num_features);
void freeGraph(Graph* graph);
int readCSVAndBuildGraph(const char* filename, Graph* graph);
double cosine_similarity(double* vec_a, double* vec_b, int length);
void connect_nodes_based_on_similarity(Graph* graph, double threshold);
void writeEdgesToFile(const char* filename, Graph* graph);

void* connect_nodes_thread(void* arg);
void connect_nodes_based_on_similarity_parallel(Graph* graph, double threshold);

double get_time();
double get_energy_consumption_intel(int *cpu_model);
double get_energy_consumption_amd();
int detect_cpu_vendor();
int open_msr(int core);
int64_t read_msr(int fd, uint64_t which);
CacheMetrics measure_cache_performance(void (*func)(void));
long perf_event_open(struct perf_event_attr *hw_event, pid_t pid, int cpu, int group_fd, unsigned long flags);

#endif
