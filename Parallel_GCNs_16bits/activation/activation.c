#include "acivation.h"

void relu(Matrix* mat) {
    for (int i = 0; i < mat->row; i++) {
        for (int j = 0; j < mat->col; j++) {
            if (mat->matrix[i][j] < 0) {
                mat->matrix[i][j] = 0; // Si la valeur est négative, on la remplace par 0
            }
        }
    }
}
void softmax(Matrix* mat) {
    for (int i = 0; i < mat->row; i++) {
        float max_val = mat->matrix[i][0];
        for (int j = 1; j < mat->col; j++) {
            if (mat->matrix[i][j] > max_val) max_val = mat->matrix[i][j];
        }

        float sum_exp = 0.0;
        for (int j = 0; j < mat->col; j++) {
            sum_exp += exp(mat->matrix[i][j] - max_val);
        }

        for (int j = 0; j < mat->col; j++) {
            mat->matrix[i][j] = exp(mat->matrix[i][j] - max_val) / sum_exp;
        }
    }
}
void apply_relu_derivative(Matrix* gradient, Matrix* activations) {
    for (int i = 0; i < gradient->row; i++) {
        for (int j = 0; j < gradient->col; j++) {
            if (activations->matrix[i][j] <= 0) {
                gradient->matrix[i][j] = 0;  // Gradient annulé pour les entrées négatives
            }
        }
    }
}
// Debut Parrallelisation sans compression de la matrice 

// Fonction ReLU exécutée par chaque thread 
void* relu_thread(void* arg) {
    ReluThreadData* data = (ReluThreadData*)arg;
    
    for (int i = data->thread_id; i < data->mat->row; i += NUM_THREADS) {
        for (int j = 0; j < data->mat->col; j++) {
            data->mat->matrix[i][j] = data->mat->matrix[i][j] > 0 ? data->mat->matrix[i][j] : 0;
        }
    }
    return NULL;
}

// Fonction ReLU parallèle 
void relu_parallel(Matrix* mat) {
    pthread_t threads[NUM_THREADS];
    ReluThreadData thread_data[NUM_THREADS];
    
    for (int t = 0; t < NUM_THREADS; t++) {
        thread_data[t] = (ReluThreadData){
            .mat = mat,
            .thread_id = t,
        };
        pthread_create(&threads[t], NULL, relu_thread, &thread_data[t]);
    }
    
    // Attente des threads
    for (int t = 0; t < NUM_THREADS; t++) {
        pthread_join(threads[t], NULL);
    }
}

// Fonction softmax exécutée par chaque thread avec optimisations
void* softmax_thread(void* arg) {
    SoftmaxThreadData* data = (SoftmaxThreadData*)arg;
    
    for (int i = data->thread_id; i < data->mat->row; i += NUM_THREADS) {
        float* row = data->mat->matrix[i];
        
        // Trouver le max de la ligne avec vectorisation manuelle
        float max_val = row[0];
        int j = 1;
        // Traitement par groupes de 4 pour optimiser le cache
        for (; j + 3 < data->mat->col; j += 4) {
            if (row[j] > max_val) max_val = row[j];
            if (row[j+1] > max_val) max_val = row[j+1];
            if (row[j+2] > max_val) max_val = row[j+2];
            if (row[j+3] > max_val) max_val = row[j+3];
        }
        // Traitement des éléments restants
        for (; j < data->mat->col; j++) {
            if (row[j] > max_val) max_val = row[j];
        }

        // Calcul de la somme des exponentielles avec optimisations
        float sum_exp = 0.0f;
        j = 0;
        // Vectorisation manuelle pour le calcul des exponentielles
        for (; j + 3 < data->mat->col; j += 4) {
            float exp0 = expf(row[j] - max_val);
            float exp1 = expf(row[j+1] - max_val);
            float exp2 = expf(row[j+2] - max_val);
            float exp3 = expf(row[j+3] - max_val);
            
            // Stocker temporairement pour éviter de recalculer
            row[j] = exp0;
            row[j+1] = exp1;
            row[j+2] = exp2;
            row[j+3] = exp3;
            
            sum_exp += exp0 + exp1 + exp2 + exp3;
        }
        // Traitement des éléments restants
        for (; j < data->mat->col; j++) {
            float exp_val = expf(row[j] - max_val);
            row[j] = exp_val;
            sum_exp += exp_val;
        }

        // Normalisation optimisée
        float inv_sum = 1.0f / sum_exp; // Éviter les divisions répétées
        j = 0;
        for (; j + 3 < data->mat->col; j += 4) {
            row[j] *= inv_sum;
            row[j+1] *= inv_sum;
            row[j+2] *= inv_sum;
            row[j+3] *= inv_sum;
        }
        for (; j < data->mat->col; j++) {
            row[j] *= inv_sum;
        }
    }
    return NULL;
}

void softmax_parallel(Matrix* mat) {
    pthread_t threads[NUM_THREADS];
    SoftmaxThreadData thread_data[NUM_THREADS];

    // Création des threads avec répartition cyclique
    for (int i = 0; i < NUM_THREADS; i++) {
        thread_data[i] = (SoftmaxThreadData){
            .mat = mat,
            .thread_id = i,
        };
        
       pthread_create(&threads[i], NULL, softmax_thread, &thread_data[i]) ;
    }

    // Attente des threads
    for (int i = 0; i < NUM_THREADS; i++) {
       pthread_join(threads[i], NULL);
    }
}

void* relu_deriv_thread(void* arg) {
    DeriveReluThreadData* data = (DeriveReluThreadData*)arg;
    
    for (int i = data->thread_id; i < data->grad->row; i += NUM_THREADS) {
        float* grad_row = data->grad->matrix[i];
        float* act_row = data->act->matrix[i];
        
        // Vectorisation manuelle pour améliorer les performances
        int j = 0;
        for (; j + 3 < data->grad->col; j += 4) {
            // Version optimisée sans branchement avec vectorisation
            grad_row[j] *= (act_row[j] > 0.0f) ? 1.0f : 0.0f;
            grad_row[j+1] *= (act_row[j+1] > 0.0f) ? 1.0f : 0.0f;
            grad_row[j+2] *= (act_row[j+2] > 0.0f) ? 1.0f : 0.0f;
            grad_row[j+3] *= (act_row[j+3] > 0.0f) ? 1.0f : 0.0f;
        }
        // Traitement des éléments restants
        for (; j < data->grad->col; j++) {
            grad_row[j] *= (act_row[j] > 0.0f) ? 1.0f : 0.0f;
        }
    }
    return NULL;
}

void apply_relu_derivative_parallel(Matrix* grad, Matrix* act) {
    // Vérification des dimensions
    if (grad->row != act->row || grad->col != act->col) {
        fprintf(stderr, "Erreur: Dimensions des matrices incompatibles\n");
        return;
    }

    pthread_t threads[NUM_THREADS];
    DeriveReluThreadData thread_data[NUM_THREADS];

    // Création des threads avec répartition cyclique
    for (int t = 0; t < NUM_THREADS; t++) {
        thread_data[t] = (DeriveReluThreadData){
            .grad = grad,
            .act = act,
            .thread_id = t,
        };

       pthread_create(&threads[t], NULL, relu_deriv_thread, &thread_data[t]);
    }

    // Attente des threads
    for (int t = 0; t < NUM_THREADS; t++) {
        pthread_join(threads[t], NULL);
    }
}

// Fin Parrallelisation sans compression de la matrice 
