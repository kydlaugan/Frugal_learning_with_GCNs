#include "optimizer.h"

void initialize_optimizer(OptimizerState* opt, int rows, int cols) {
    opt->t = 0;
    opt->m = *createMatrix(rows, cols);  // Initialisation à 0
    opt->v = *createMatrix(rows, cols);
    opt->cache = *createMatrix(rows, cols);
    opt->velocity = *createMatrix(rows, cols);  // Ajout de velocity pour Momentum

    // Remplir toutes les matrices avec zéro
    for (int i = 0; i < rows; i++) {
        for (int j = 0; j < cols; j++) {
            opt->m.matrix[i][j] = 0.0;
            opt->v.matrix[i][j] = 0.0;
            opt->cache.matrix[i][j] = 0.0;
            opt->velocity.matrix[i][j] = 0.0;  // Initialiser velocity à 0
        }
    }
}


void update_weights_with_optimizer(Matrix* weights, Matrix* gradients, OptimizerState* opt, double learning_rate) {

    //   // Affichage des dimensions des matrices d'entrée
    // printf("Dimensions de weights: %d x %d\n", weights->row, weights->col);
    // printf("Dimensions de gradients: %d x %d\n", gradients->row, gradients->col);

    // // Vérification des dimensions pour la multiplication
    // if (weights->col != gradients->row) {
    //     // Si les dimensions ne correspondent pas, on tente de transposer mat1
    //     printf("Dimensions incompatibles, tentative de transposition de weights...\n");
    //     *weights = transpose(weights);
    //     printf("Transposition réussie: Nouvelle dimension de weights: %d x %d\n", weights->row, weights->col);
      
    // }
    // if (weights->col != gradients->row) {
    //     // Si les dimensions ne correspondent pas, on tente de transposer mat1
    //     printf("Dimensions incompatibles, tentative de transposition de  gradients...\n");
    //     *gradients = transpose(gradients);
    //     printf("Transposition réussie: Nouvelle dimension de  gradients: %d x %d\n", gradients->row, gradients->col);
      
    // }
    opt->t += 1; // Incrémentation du compteur de temps pour Adam

    for (int i = 0; i < weights->row; i++) {
        for (int j = 0; j < weights->col; j++) {
            double grad = gradients->matrix[i][j];

            if (OPTIMIZER == 0) { // Descente de gradient classique (SGD)
                weights->matrix[i][j] -= learning_rate * grad;
            }

            else if (OPTIMIZER == 1) { // Adam
                opt->m.matrix[i][j] = BETA1 * opt->m.matrix[i][j] + (1 - BETA1) * grad;
                opt->v.matrix[i][j] = BETA2 * opt->v.matrix[i][j] + (1 - BETA2) * grad * grad;

                double m_hat = opt->m.matrix[i][j] / (1 - pow(BETA1, opt->t));
                double v_hat = opt->v.matrix[i][j] / (1 - pow(BETA2, opt->t));
               // printf("la valeur est : %Lf" , v_hat);
                weights->matrix[i][j] -= learning_rate * m_hat / (sqrt(v_hat) + EPSILON);
            }

            else if (OPTIMIZER == 2) { // RMSprop
                opt->cache.matrix[i][j] = DECAY_RATE * opt->cache.matrix[i][j] + (1 - DECAY_RATE) * grad * grad;
                weights->matrix[i][j] -= learning_rate * grad / (sqrt(opt->cache.matrix[i][j]) + EPSILON);
            }

            else if (OPTIMIZER == 3) { // SGD avec Momentum
                opt->velocity.matrix[i][j] = MOMENTUM * opt->velocity.matrix[i][j] + learning_rate * grad;
                weights->matrix[i][j] -= opt->velocity.matrix[i][j];
            }
        }
    }
}

void free_optimizer(OptimizerState* opt) {
    freeMatrix(&opt->m);
    freeMatrix(&opt->v);
    freeMatrix(&opt->cache);
}


void* update_weights_thread(void* arg) {
    OptimizerThreadArgs* args = (OptimizerThreadArgs*)arg;
    
    for (int i = args->thread_id; i < args->weights->row; i += NUM_THREADS) {
        double* weight_row = args->weights->matrix[i];
        double* grad_row = args->gradients->matrix[i];
        
        // Vectorisation manuelle pour améliorer les performances
        int j = 0;
        for (; j + 3 < args->weights->col; j += 4) {
            // Traitement vectorisé pour 4 éléments à la fois
            for (int k = 0; k < 4; k++) {
                double grad = grad_row[j + k];

                switch(OPTIMIZER) {
                    case 0: // SGD optimisé
                        weight_row[j + k] -= args->learning_rate * grad;
                        break;
                        
                    case 1: // Adam avec optimisations
                    {
                        double* m_ptr = &args->opt->m.matrix[i][j + k];
                        double* v_ptr = &args->opt->v.matrix[i][j + k];
                        
                        *m_ptr = BETA1 * (*m_ptr) + (1 - BETA1) * grad;
                        *v_ptr = BETA2 * (*v_ptr) + (1 - BETA2) * grad * grad;

                        // Utilisation de pow au lieu de pow pour de meilleures performances
                        double m_hat = *m_ptr / (1 - pow(BETA1, args->opt->t));
                        double v_hat = *v_ptr / (1 - pow(BETA2, args->opt->t));
                        
                        // Éviter la division en utilisant la multiplication par l'inverse
                        double inv_sqrt = 1.0 / (sqrt(v_hat) + EPSILON);
                        weight_row[j + k] -= args->learning_rate * m_hat * inv_sqrt;
                        break;
                    }
                    
                    case 2: // RMSprop avec optimisations
                    {
                        double* cache_ptr = &args->opt->cache.matrix[i][j + k];
                        *cache_ptr = DECAY_RATE * (*cache_ptr) + (1 - DECAY_RATE) * grad * grad;
                        double inv_sqrt = 1.0 / (sqrt(*cache_ptr) + EPSILON);
                        weight_row[j + k] -= args->learning_rate * grad * inv_sqrt;
                        break;
                    }
                    
                    case 3: // SGD avec Momentum
                    {
                        double* vel_ptr = &args->opt->velocity.matrix[i][j + k];
                        *vel_ptr = MOMENTUM * (*vel_ptr) + args->learning_rate * grad;
                        weight_row[j + k] -= *vel_ptr;
                        break;
                    }
                }
            }
        }
        
        // Traitement des éléments restants
        for (; j < args->weights->col; j++) {
            double grad = grad_row[j];

            switch(OPTIMIZER) {
                case 0: // SGD
                    weight_row[j] -= args->learning_rate * grad;
                    break;
                    
                case 1: // Adam
                    args->opt->m.matrix[i][j] = BETA1 * args->opt->m.matrix[i][j] + (1 - BETA1) * grad;
                    args->opt->v.matrix[i][j] = BETA2 * args->opt->v.matrix[i][j] + (1 - BETA2) * grad * grad;

                    double m_hat = args->opt->m.matrix[i][j] / (1 - pow(BETA1, args->opt->t));
                    double v_hat = args->opt->v.matrix[i][j] / (1 - pow(BETA2, args->opt->t));
                    weight_row[j] -= args->learning_rate * m_hat / (sqrt(v_hat) + EPSILON);
                    break;
                    
                case 2: // RMSprop
                    args->opt->cache.matrix[i][j] = DECAY_RATE * args->opt->cache.matrix[i][j] + (1 - DECAY_RATE) * grad * grad;
                    weight_row[j] -= args->learning_rate * grad / (sqrt(args->opt->cache.matrix[i][j]) + EPSILON);
                    break;
                    
                case 3: // SGD avec Momentum
                    args->opt->velocity.matrix[i][j] = MOMENTUM * args->opt->velocity.matrix[i][j] + args->learning_rate * grad;
                    weight_row[j] -= args->opt->velocity.matrix[i][j];
                    break;
            }
        }
    }
    return NULL;
}

void update_weights_with_optimizer_parallel(Matrix* weights, Matrix* gradients, 
                                          OptimizerState* opt, double learning_rate) {
    opt->t += 1; // Incrémentation du compteur de temps (une seule fois)

    pthread_t threads[NUM_THREADS];
    OptimizerThreadArgs thread_args[NUM_THREADS];

    // Création des threads avec répartition cyclique
    for (int i = 0; i < NUM_THREADS; i++) {
        thread_args[i] = (OptimizerThreadArgs){
            .weights = weights,
            .gradients = gradients,
            .opt = opt,
            .learning_rate = learning_rate,
            .thread_id = i,
        };
        pthread_create(&threads[i], NULL, update_weights_thread, &thread_args[i]) ;
        
    }

    // Attente des threads
    for (int i = 0; i < NUM_THREADS; i++) {
       pthread_join(threads[i], NULL) ;
    }
}
