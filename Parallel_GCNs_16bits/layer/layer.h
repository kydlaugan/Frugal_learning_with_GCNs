#include "../activation/acivation.h"

#ifndef LAYER_H
#define LAYER_H

#define INPUT_DIM 500
#define HIDDEN_DIM 300
#define HIDDEN_DIM_2 100
#define OUTPUT_DIM 3

typedef struct {
    Matrix* weight; // Poids de la couche
    Matrix* bias;   // Biais de la couche
    int input_dim;
    int output_dim;
    char activation[10]; // Type d'activation : "relu" ou "softmax"
} GCNLayer;


void initialize_layer(GCNLayer* layer, int input_dim, int output_dim, const char* activation);
void free_layer(GCNLayer* layer);
Matrix* predict(Matrix* featureMatrix, Matrix* adjacencyMatrix, GCNLayer* layers[], char* activations[]);
void check_class_distribution(Matrix* labels);

Matrix* predict_csr(Matrix* featureMatrix, SparseMatrixCSR*  adjacencyMatrix, GCNLayer* layers[], char* activations[]);
Matrix* predict_csc(Matrix* featureMatrix, SparseMatrixCSC*  adjacencyMatrix, GCNLayer* layers[], char* activations[]);
#endif
