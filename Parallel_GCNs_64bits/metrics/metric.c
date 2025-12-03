#include "metric.h"

double compute_loss(Matrix* predictions, Matrix* labels) {
    double loss = 0.0;
    const double epsilon = 1e-10; // Évite log(0)

    for (int i = 0; i < labels->row; i++) {
        for (int j = 0; j < labels->col; j++) {
            // Clip les prédictions pour éviter log(0) ou log(>1)
            double pred_value = fmax(epsilon, fmin(1.0 - epsilon, predictions->matrix[i][j]));
            loss += labels->matrix[i][j] * log(pred_value);
        }
    }
    return -loss / labels->row; // Moyenne sur les exemples
}





//Évaluation de l'accuracy
double compute_accuracy(Matrix* predictions, Matrix* labels) {
    int correct = 0;
    for (int i = 0; i < labels->row; i++) {
        int pred_idx = 0, label_idx = 0;
        double max_pred = -1e9, max_label = -1e9;

        for (int j = 0; j < labels->col; j++) {
            if (predictions->matrix[i][j] > max_pred) {
                max_pred = predictions->matrix[i][j];
                pred_idx = j;
            }
            if (labels->matrix[i][j] > max_label) {
                max_label = labels->matrix[i][j];
                label_idx = j;
            }
        }
        if (pred_idx == label_idx) {
            correct++;
        }
    }
    return (double)correct / labels->row;
}

// Function to compute all metrics
void compute_metrics(Matrix* predictions, Matrix* labels) {
    // Validate input
    if (predictions->row != labels->row || predictions->col != labels->col) {
        printf("Error: Matrix dimensions mismatch\n");
        return;
    }

    int num_samples = labels->row;
    int num_classes = labels->col;

    // Arrays to store per-class counts
    int* true_positives = (int*)calloc(num_classes, sizeof(int));
    int* false_positives = (int*)calloc(num_classes, sizeof(int));
    int* false_negatives = (int*)calloc(num_classes, sizeof(int));
    int* class_counts = (int*)calloc(num_classes, sizeof(int)); // Total samples per class
    int correct = 0;

    // Iterate over samples
    for (int i = 0; i < num_samples; i++) {
        int pred_idx = 0, label_idx = 0;
        double max_pred = -1e9, max_label = -1e9;

        // Find predicted and true class indices
        for (int j = 0; j < num_classes; j++) {
            if (predictions->matrix[i][j] > max_pred) {
                max_pred = predictions->matrix[i][j];
                pred_idx = j;
            }
            if (labels->matrix[i][j] > max_label) {
                max_label = labels->matrix[i][j];
                label_idx = j;
            }
        }

        // Update counts
        class_counts[label_idx]++; // Increment true class count
        if (pred_idx == label_idx) {
            true_positives[label_idx]++;
            correct++;
        } else {
            false_positives[pred_idx]++;
            false_negatives[label_idx]++;
        }
    }

    // Compute and print per-class metrics
    printf("\nPer-Class Metrics:\n");
    double* precision = (double*)calloc(num_classes, sizeof(double));
    double* recall = (double*)calloc(num_classes, sizeof(double));
    double* f1_score = (double*)calloc(num_classes, sizeof(double));

    double total_precision = 0.0, total_recall = 0.0, total_f1 = 0.0;
    int valid_classes = 0;

    for (int j = 0; j < num_classes; j++) {
        if (class_counts[j] == 0) {
            printf("Class %d: No samples\n", j);
            continue;
        }

        // Precision: TP / (TP + FP)
        precision[j] = true_positives[j] / (double)(true_positives[j] + false_positives[j]);
        if (true_positives[j] + false_positives[j] == 0) precision[j] = 0.0;

        // Recall: TP / (TP + FN)
        recall[j] = true_positives[j] / (double)(true_positives[j] + false_negatives[j]);
        if (true_positives[j] + false_negatives[j] == 0) recall[j] = 0.0;

        // F1 Score: 2 * (precision * recall) / (precision + recall)
        f1_score[j] = (precision[j] + recall[j] > 0) ? 
                      2 * (precision[j] * recall[j]) / (precision[j] + recall[j]) : 0.0;

        // Accuracy per class: TP / total samples in class
        double class_accuracy = true_positives[j] / (double)class_counts[j];

        printf("Class %d:\n", j);
        printf("  Accuracy: %.4f\n", class_accuracy);
        printf("  Precision: %.4f\n", precision[j]);
        printf("  Recall: %.4f\n", recall[j]);
        printf("  F1 Score: %.4f\n", f1_score[j]);

        total_precision += precision[j];
        total_recall += recall[j];
        total_f1 += f1_score[j];
        valid_classes++;
    }

    // Overall metrics (macro-averaged)
    double overall_accuracy = (double)correct / num_samples;
    double overall_precision = valid_classes > 0 ? total_precision / valid_classes : 0.0;
    double overall_recall = valid_classes > 0 ? total_recall / valid_classes : 0.0;
    double overall_f1 = valid_classes > 0 ? total_f1 / valid_classes : 0.0;

    printf("\nOverall Metrics (Macro-Averaged):\n");
    printf("  Accuracy: %.4f\n", overall_accuracy);
    printf("  Precision: %.4f\n", overall_precision);
    printf("  Recall: %.4f\n", overall_recall);
    printf("  F1 Score: %.4f\n", overall_f1);

    // Clean up
    free(true_positives);
    free(false_positives);
    free(false_negatives);
    free(class_counts);
    free(precision);
    free(recall);
    free(f1_score);
}


// Debut Parrallelisation sans compression de la matrice 

void* compute_loss_thread(void* arg) {
    LossThreadData* data = (LossThreadData*)arg;
    double local_loss = 0.0f;

    for (int i = data->thread_id; i < data->labels->row; i += NUM_THREADS) {
        double* pred_row = data->predictions->matrix[i];
        double* label_row = data->labels->matrix[i];
        
        // Vectorisation manuelle pour améliorer les performances
        int j = 0;
        for (; j + 3 < data->labels->col; j += 4) {
            // Clipping optimisé avec des comparaisons branchement-free
            double pred0 = fmax(1e-8, fmin(1.0f - 1e-8, pred_row[j]));
            double pred1 = fmax(1e-8, fmin(1.0f - 1e-8, pred_row[j+1]));
            double pred2 = fmax(1e-8, fmin(1.0f - 1e-8, pred_row[j+2]));
            double pred3 = fmax(1e-8, fmin(1.0f - 1e-8, pred_row[j+3]));
            
            local_loss += label_row[j] * log(pred0);
            local_loss += label_row[j+1] * log(pred1);
            local_loss += label_row[j+2] * log(pred2);
            local_loss += label_row[j+3] * log(pred3);
        }
        // Traitement des éléments restants
        for (; j < data->labels->col; j++) {
            double pred_value = fmax(1e-8, fmin(1.0f - 1e-8, pred_row[j]));
            local_loss += label_row[j] * log(pred_value);
        }
    }

    data->partial_loss = local_loss;
    return NULL;
}

double compute_loss_parallel(Matrix* predictions, Matrix* labels) {
    pthread_t threads[NUM_THREADS];
    LossThreadData thread_data[NUM_THREADS];
    double total_loss = 0.0;

    for (int i = 0; i < NUM_THREADS; i++) {
        thread_data[i] = (LossThreadData){
            .predictions = predictions,
            .labels = labels,
            .partial_loss = 0.0,
            .thread_id = i,
        };

       pthread_create(&threads[i], NULL, compute_loss_thread, &thread_data[i]);
    }

    // Agrégation des résultats
    for (int i = 0; i < NUM_THREADS; i++) {
        pthread_join(threads[i], NULL);
        total_loss += thread_data[i].partial_loss;
    }

    return -total_loss / labels->row;
}

void* compute_accuracy_thread(void* arg) {
    AccuracyThreadData* data = (AccuracyThreadData*)arg;
    data->local_correct = 0;

    for (int i = data->thread_id; i < data->labels->row; i += NUM_THREADS) {
        double* pred_row = data->predictions->matrix[i];
        double* label_row = data->labels->matrix[i];
        
        int pred_idx = 0, label_idx = 0;
        double max_pred = -FLT_MAX, max_label = -FLT_MAX;

        // Trouver les indices des valeurs max avec vectorisation partielle
        int j = 0;
        // Traitement par groupes de 4 pour optimiser le cache
        for (; j + 3 < data->labels->col; j += 4) {
            // Optimisation: traitement vectorisé de la recherche du maximum
            if (pred_row[j] > max_pred) {
                max_pred = pred_row[j];
                pred_idx = j;
            }
            if (pred_row[j+1] > max_pred) {
                max_pred = pred_row[j+1];
                pred_idx = j+1;
            }
            if (pred_row[j+2] > max_pred) {
                max_pred = pred_row[j+2];
                pred_idx = j+2;
            }
            if (pred_row[j+3] > max_pred) {
                max_pred = pred_row[j+3];
                pred_idx = j+3;
            }
            
            if (label_row[j] > max_label) {
                max_label = label_row[j];
                label_idx = j;
            }
            if (label_row[j+1] > max_label) {
                max_label = label_row[j+1];
                label_idx = j+1;
            }
            if (label_row[j+2] > max_label) {
                max_label = label_row[j+2];
                label_idx = j+2;
            }
            if (label_row[j+3] > max_label) {
                max_label = label_row[j+3];
                label_idx = j+3;
            }
        }
        // Traitement des éléments restants
        for (; j < data->labels->col; j++) {
            if (pred_row[j] > max_pred) {
                max_pred = pred_row[j];
                pred_idx = j;
            }
            if (label_row[j] > max_label) {
                max_label = label_row[j];
                label_idx = j;
            }
        }

        // Comparaison des indices
        if (pred_idx == label_idx) {
            data->local_correct++;
        }
    }
    return NULL;
}

double compute_accuracy_parallel(Matrix* predictions, Matrix* labels) {
    pthread_t threads[NUM_THREADS];
    AccuracyThreadData thread_data[NUM_THREADS];
    int total_correct = 0;

    // Création des threads
    for (int i = 0; i < NUM_THREADS; i++) {
        thread_data[i] = (AccuracyThreadData){
            .predictions = predictions,
            .labels = labels,
            .local_correct = 0,
            .thread_id = i,
        };

       pthread_create(&threads[i], NULL, compute_accuracy_thread, &thread_data[i]);
    }

    // Agrégation des résultats
    for (int i = 0; i < NUM_THREADS; i++) {
        pthread_join(threads[i], NULL) ;
        total_correct += thread_data[i].local_correct;
    }

    return (labels->row > 0) ? (double)total_correct / labels->row : 0.0;
}

//Fin Parrallelisation sans compression de la matrice 
