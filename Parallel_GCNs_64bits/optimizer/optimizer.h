#include "../matrix/matrix.h"

#ifndef OPTIMIZER_H
#define OPTIMIZER_H

#define NUM_EPOCHS 100
#define LEARNING_RATE 0.02

#define BETA1 0.9  // Adam
#define BETA2 0.999 // Adam
#define EPSILON 1e-8 // Petite valeur pour éviter la division par zéro
#define DECAY_RATE 0.99 // RMSprop
#define OPTIMIZER 1
  // 0 = SGD, 1 = Adam, 2 = RMSprop , 3 = Momentum
#define MOMENTUM 0.9 


// Définition de l'optimiseur avec momentum
typedef struct {
    Matrix m;      // Pour Adam : premier moment
    Matrix v;      // Pour Adam : second moment
    Matrix cache;  // Pour RMSprop
    Matrix velocity; // Pour Momentum
    int t;  // Temps pour Adam
} OptimizerState;

typedef struct {
    Matrix* weights;
    Matrix* gradients;
    OptimizerState* opt;
    double learning_rate;
    int thread_id;
} OptimizerThreadArgs;

void initialize_optimizer(OptimizerState* opt, int rows, int cols);
void update_weights_with_optimizer(Matrix* weights, Matrix* gradients, OptimizerState* opt, double learning_rate);
void free_optimizer(OptimizerState* opt);
void* update_weights_thread(void* arg);
void update_weights_with_optimizer_parallel(Matrix* weights, Matrix* gradients, 
                                          OptimizerState* opt, double learning_rate) ;

#endif