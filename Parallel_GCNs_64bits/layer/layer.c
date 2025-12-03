#include "layer.h"

void initialize_layer(GCNLayer* layer, int input_dim, int output_dim, const char* activation) {
    layer->input_dim = input_dim;
    layer->output_dim = output_dim;
    layer->weight = createMatrix(input_dim, output_dim); // Initialisation des poids
    layer->bias = createMatrix(1, output_dim); // Initialisation des biais
    //double limit = sqrt(6.0 / (layer->input_dim + layer->output_dim));
    double scale = strcmp(activation, "relu") == 0 ? sqrt(2.0 / input_dim) :  sqrt(2.0 / (layer->input_dim + layer->output_dim));
     for (int i = 0; i < layer->weight->row; i++) {
        for (int j = 0; j < layer->weight->col; j++) {
        //layer->weight->matrix[i][j] = ((double)rand() / RAND_MAX) * 0.01;
            layer->weight->matrix[i][j] =  ((double)rand() / RAND_MAX) * 2 * scale - scale;
           //layer->weight->matrix[i][j] = ((double)rand() / RAND_MAX) - 0.5; // Valeurs aléatoires entre -0.5 et 0.5
           //layer->weight->matrix[i][j] = ((double)rand() / RAND_MAX) * 2 * limit - limit;

        }
    }
     for (int j = 0; j < layer->bias->col; j++) {
     //layer->bias->matrix[0][j] = ((double)rand() / RAND_MAX) * 2 * scale - scale;
    //layer->bias->matrix[0][j] = ((double)rand() / RAND_MAX) * 0.01;
    layer->bias->matrix[0][j] =((double)rand() / RAND_MAX) - 0.5;
        
    }
    strcpy(layer->activation, activation);
}

void free_layer(GCNLayer* layer) {
    if (layer->weight != NULL) {
        freeMatrix(layer->weight);
        free(layer->weight);
    }
    if (layer->bias != NULL) {
        freeMatrix(layer->bias);
        free(layer->bias);
    }
}

Matrix* predict(Matrix* featureMatrix, Matrix* adjacencyMatrix, GCNLayer* layers[], char* activations[]) {
    Matrix* activations_cache[NUM_LAYERS + 1];
    activations_cache[0] = featureMatrix; // Initialisation avec les features d'entrée

    for (int i = 0; i < NUM_LAYERS; i++) {
        // Propagation avant à travers les couches du GCN
        activations_cache[i + 1] = multiplyMatrices(adjacencyMatrix, activations_cache[i]);
        activations_cache[i + 1] = multiplyMatrices(activations_cache[i + 1], layers[i]->weight);
        add_bias(activations_cache[i + 1], layers[i]->bias);

        // Application de l'activation
        if (strcmp(activations[i], "relu") == 0) {
            relu(activations_cache[i + 1]);
        } else if (strcmp(activations[i], "softmax") == 0) {
            softmax(activations_cache[i + 1]);
        }

      
    }

    return activations_cache[NUM_LAYERS]; // Retourne les prédictions finales
}

void check_class_distribution(Matrix* labels) {
    int class_counts[OUTPUT_DIM] = {0};

    for (int i = 0; i < labels->row; i++) {
        for (int j = 0; j < OUTPUT_DIM; j++) {
            if (labels->matrix[i][j] == 1.0) {
                class_counts[j]++;
                break;
            }
        }
    }

    for (int j = 0; j < OUTPUT_DIM; j++) {
        printf("Classe %d : %d exemples (%.2f%%)\n", j, class_counts[j], (class_counts[j] * 100.0) / labels->row);
    }
}



Matrix* predict_csr(Matrix* featureMatrix, SparseMatrixCSR*  adjacencyMatrix, GCNLayer* layers[], char* activations[]) {
    Matrix* activations_cache[NUM_LAYERS + 1];
    activations_cache[0] = featureMatrix; // Initialisation avec les features d'entrée

    for (int i = 0; i < NUM_LAYERS; i++) {
        // Propagation avant à travers les couches du GCN
        activations_cache[i + 1] = csr_dense_multiply(adjacencyMatrix, activations_cache[i]);
        activations_cache[i + 1] = multiplyMatrices(activations_cache[i + 1], layers[i]->weight);
        add_bias(activations_cache[i + 1], layers[i]->bias);

        // Application de l'activation
        if (strcmp(activations[i], "relu") == 0) {
            relu(activations_cache[i + 1]);
        } else if (strcmp(activations[i], "softmax") == 0) {
            softmax(activations_cache[i + 1]);
        }

      
    }

    return activations_cache[NUM_LAYERS]; // Retourne les prédictions finales
}


Matrix* predict_csc(Matrix* featureMatrix, SparseMatrixCSC*  adjacencyMatrix, GCNLayer* layers[], char* activations[]) {
    Matrix* activations_cache[NUM_LAYERS + 1];
    activations_cache[0] = featureMatrix; // Initialisation avec les features d'entrée

    for (int i = 0; i < NUM_LAYERS; i++) {
        // Propagation avant à travers les couches du GCN
        activations_cache[i + 1] = csc_dense_multiply(adjacencyMatrix, activations_cache[i]);
        activations_cache[i + 1] = multiplyMatrices(activations_cache[i + 1], layers[i]->weight);
        add_bias(activations_cache[i + 1], layers[i]->bias);

        // Application de l'activation
        if (strcmp(activations[i], "relu") == 0) {
            relu(activations_cache[i + 1]);
        } else if (strcmp(activations[i], "softmax") == 0) {
            softmax(activations_cache[i + 1]);
        }

      
    }

    return activations_cache[NUM_LAYERS]; // Retourne les prédictions finales
}
