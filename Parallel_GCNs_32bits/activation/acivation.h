#include "../matrix/matrix.h"

#ifndef ACTIVATION_H
#define ACTIVATION_H

typedef struct {
    Matrix* mat;
    int thread_id;
} ReluThreadData;

typedef struct {
    Matrix* mat;
    int thread_id;
} SoftmaxThreadData;

typedef struct {
    Matrix* grad;
    Matrix* act;
    int thread_id;
} DeriveReluThreadData;

void relu(Matrix* mat);
void softmax(Matrix* mat);
void apply_relu_derivative(Matrix* gradient, Matrix* activations) ;

// Debut Parrallelisation sans compression de la matrice 
void* relu_thread(void* arg);
void relu_parallel(Matrix* mat);
void* softmax_thread(void* arg);
void softmax_parallel(Matrix* mat);
void* relu_deriv_thread(void* arg);
void apply_relu_derivative_parallel(Matrix* grad, Matrix* act);
// Fin Parrallelisation sans compression de la matrice 

#endif