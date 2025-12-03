#include "../matrix/matrix.h"

#ifndef METRIC_H
#define METRIC_H

typedef struct {
    Matrix* predictions;
    Matrix* labels;
    double partial_loss;
    int thread_id;
} LossThreadData;

typedef struct {
    Matrix* predictions;
    Matrix* labels;
    int local_correct;
    int thread_id;
} AccuracyThreadData;

double compute_loss(Matrix* predictions, Matrix* labels) ;
double compute_accuracy(Matrix* predictions, Matrix* labels);
void compute_metrics(Matrix* predictions, Matrix* labels);
// Debut Parrallelisation sans compression de la matrice 
void* compute_loss_thread(void* arg);
double compute_loss_parallel(Matrix* predictions, Matrix* labels);
void* compute_accuracy_thread(void* arg);
double compute_accuracy_parallel(Matrix* predictions, Matrix* labels);

// Fin Parrallelisation sans compression de la matrice 
#endif