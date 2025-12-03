#include "matrix.h"


Matrix* createMatrix(int rows, int cols) {
    Matrix* mat = (Matrix*)malloc(sizeof(Matrix)); // Allocation pour la structure Matrix
    if (mat == NULL) {
        perror("Erreur d'allocation de mémoire pour la matrice");
        exit(EXIT_FAILURE);
    }
    mat->row = rows;
    mat->col = cols;
    mat->matrix = (float**)malloc(rows * sizeof(float*));
    if (mat->matrix == NULL) {
        perror("Erreur d'allocation de mémoire pour les lignes de la matrice");
        free(mat); // Libération de la mémoire allouée pour Matrix
        exit(EXIT_FAILURE);
    }

    for (int i = 0; i < rows; i++) {
        mat->matrix[i] = (float*)calloc(cols, sizeof(float));
        if (mat->matrix[i] == NULL) {
            perror("Erreur d'allocation de mémoire pour les colonnes de la matrice");
            for (int j = 0; j < i; j++) {
                free(mat->matrix[j]); // Libération des colonnes déjà allouées
            }
            free(mat->matrix);
            free(mat); // Libération de la mémoire allouée pour Matrix
            exit(EXIT_FAILURE);
        }
    }
    return mat;
}

// Fonction pour créer et initialiser la matrice d'adjacence
Matrix* createAdjacencyMatrix(Graph* graph) {
int num_nodes = (graph->number_of_nodes[0] << 8) | graph->number_of_nodes[1];
Matrix* adjMatrix = createMatrix(num_nodes, num_nodes);
    if (adjMatrix->matrix == NULL) {
        fprintf(stderr, "Erreur d'allocation mémoire pour la matrice d'adjacence\n");
        exit(EXIT_FAILURE);
    }
    // Remplissage de la matrice d'adjacence
int num_edges = (graph->number_of_edges[0] << 8) | graph->number_of_edges[1];
for (int i = 0; i < num_edges; i++) {
    int src = (graph->edges[i].src[0] << 8) | graph->edges[i].src[1];
    int dest = (graph->edges[i].dest[0] << 8) | graph->edges[i].dest[1];
        adjMatrix->matrix[src][dest] = 1.0; // Indiquer qu'il y a une arête
        adjMatrix->matrix[dest][src] = 1.0; // Si le graphe est non orienté
    }

    return adjMatrix;
}



Matrix* createFeatureMatrix(Graph* graph) {
int num_nodes = (graph->number_of_nodes[0] << 8) | graph->number_of_nodes[1];
Matrix* features_matrix = createMatrix(num_nodes, graph->nodes[0].num_features);
    if (features_matrix->matrix == NULL) {
        fprintf(stderr, "Erreur d'allocation mémoire pour la matrice de features\n");
        exit(EXIT_FAILURE);
    }
    for (int i = 0; i < features_matrix->row; i++) {
        for (int j = 0; j < features_matrix->col; j++) {
            features_matrix->matrix[i][j] = graph->nodes[i].features[j];
        }
    }

    return features_matrix;
}


// Fonction pour créer et initialiser la matrice de degré

Matrix* createDegreeMatrix(Matrix* adjacente) {
    Matrix* degreeMatrix = createMatrix(adjacente->row, adjacente->col);

    // Remplissage de la matrice de degré avec optimisations
    for (int i = 0; i < adjacente->row; i++) {
        float degree = 0.0f;
        float* adj_row = adjacente->matrix[i];  // Cache-friendly access
        
        // Vectorisation manuelle par groupes de 4
        int j = 0;
        for (; j + 3 < adjacente->col; j += 4) {
            degree += adj_row[j] + adj_row[j+1] + adj_row[j+2] + adj_row[j+3];
        }
        // Traitement des éléments restants
        for (; j < adjacente->col; j++) {
            degree += adj_row[j];
        }
        
        degreeMatrix->matrix[i][i] = degree; // Remplir l'élément diagonal
    }

    return degreeMatrix;
}

Matrix* multiplyMatrices(Matrix* mat1, Matrix* mat2) {
    // Vérification des dimensions pour la multiplication
    if (mat1->col != mat2->row) {
        fprintf(stderr, "Erreur: Les dimensions des matrices ne permettent pas la multiplication.\n");
        exit(EXIT_FAILURE);
    }
    // Création de la matrice résultat
    Matrix* result = createMatrix(mat1->row, mat2->col);

    //double start_time = get_time();
    
    // Multiplication par blocs (tiling) avec optimisations
    for (int ii = 0; ii < result->row; ii += BLOCK_SIZE) {
        for (int jj = 0; jj < result->col; jj += BLOCK_SIZE) {
            for (int kk = 0; kk < mat1->col; kk += BLOCK_SIZE) {
                // Définir les limites du bloc pour éviter les débordements
                int i_max = (ii + BLOCK_SIZE < result->row) ? ii + BLOCK_SIZE : result->row;
                int j_max = (jj + BLOCK_SIZE < result->col) ? jj + BLOCK_SIZE : result->col;
                int k_max = (kk + BLOCK_SIZE < mat1->col) ? kk + BLOCK_SIZE : mat1->col;

                // Calcul du produit pour le bloc courant avec optimisations
                for (int i = ii; i < i_max; i++) {
                    for (int k = kk; k < k_max; k++) {
                        float mat1_ik = mat1->matrix[i][k];
                        // Skip si la valeur est nulle pour économiser les calculs
                        if (mat1_ik == 0.0f) continue;
                        
                        // Vectorisation manuelle par groupes de 4
                        int j = jj;
                        for (; j + 3 < j_max; j += 4) {
                            result->matrix[i][j] += mat1_ik * mat2->matrix[k][j];
                            result->matrix[i][j+1] += mat1_ik * mat2->matrix[k][j+1];
                            result->matrix[i][j+2] += mat1_ik * mat2->matrix[k][j+2];
                            result->matrix[i][j+3] += mat1_ik * mat2->matrix[k][j+3];
                        }
                        // Traitement des éléments restants
                        for (; j < j_max; j++) {
                            result->matrix[i][j] += mat1_ik * mat2->matrix[k][j];
                        }
                    }
                }
            }
        }
    }

    // double end_time = get_time();
    // double execution_time = end_time - start_time;
    // // Print results
    // printf("Execution time (dans multiplyMatrices): %.6f seconds\n", execution_time);

    return result;
}

Matrix* normalizeAdjacencyMatrix(Matrix* adjMatrix, Matrix* degreeMatrix) {
    Matrix* normalizedMatrix = createMatrix(adjMatrix->row, adjMatrix->col);
    
    // Précalculer les racines carrées des degrés pour éviter les recalculs
    float* sqrt_degrees = (float*)malloc(adjMatrix->row * sizeof(float));
    if (!sqrt_degrees) {
        fprintf(stderr, "Erreur d'allocation mémoire pour sqrt_degrees\n");
        exit(EXIT_FAILURE);
    }
    
    // Calculer toutes les racines carrées en une seule fois
    for (int i = 0; i < adjMatrix->row; i++) {
        sqrt_degrees[i] = sqrtf(degreeMatrix->matrix[i][i]);
    }
    
    // Normalisation de la matrice d'adjacence avec optimisations
    for (int i = 0; i < adjMatrix->row; i++) {
        float degree_i = sqrt_degrees[i];
        
        // Vérification une seule fois par ligne
        if (degree_i == 0) {
            fprintf(stderr, "Erreur: Division par zéro détectée pour le nœud %d\n", i);
            free(sqrt_degrees);
            exit(EXIT_FAILURE);
        }
        
        for (int j = 0; j < adjMatrix->col; j++) {
            if (adjMatrix->matrix[i][j] > 0) {
                // Calcul de la normalisation
                if (i == j) {
                    normalizedMatrix->matrix[i][j] = 1.0f;
                } else {
                    float degree_j = sqrt_degrees[j];
                    if (degree_j == 0) {
                        fprintf(stderr, "Erreur: Division par zéro détectée pour le nœud %d\n", j);
                        free(sqrt_degrees);
                        exit(EXIT_FAILURE);
                    }
                    // Optimisation : éviter la division en utilisant la multiplication
                    float inv_product = 1.0f / (degree_i * degree_j);
                    normalizedMatrix->matrix[i][j] = adjMatrix->matrix[i][j] * inv_product;
                }
            }
        }
    }
    
    free(sqrt_degrees);
    return normalizedMatrix;
}

Matrix* add_identity_to_adjacency(Matrix* adjacency) {
    if (adjacency->row != adjacency->col) {
        printf("Erreur : La matrice d'adjacence doit être carrée !\n");
        exit(1);
    }

    Matrix* result = createMatrix(adjacency->row, adjacency->col);

    for (int i = 0; i < adjacency->row; i++) {
        for (int j = 0; j < adjacency->col; j++) {
            result->matrix[i][j] = adjacency->matrix[i][j];  // Copie de la  l'adjacence
            if (i == j) {
                result->matrix[i][j] += 1.0;  // Ajouter 1 sur la diagonale (matrice identité)
            }
        }
    }

    return result;
}


void freeMatrix(Matrix* mat) {
    for (int i = 0; i < mat->row; i++) {
        free(mat->matrix[i]);
    }
    free(mat->matrix);
}

void freeMatrix2(Matrix mat) {
    for (int i = 0; i < mat.row; i++) {
        free(mat.matrix[i]);
    }
    free(mat.matrix);
}



// Fonction pour écrire la matrice dans un fichier texte
void writeMatrixToFile(const char* filename, const Matrix work_matrix) {
    FILE* file = fopen(filename, "w");
    if (!file) {
        perror("Erreur lors de l'ouverture du fichier");
        return;
    }

    for (int i = 0; i < work_matrix.row; i++) {
        for (int j = 0; j < work_matrix.col; j++) {
            fprintf(file, "%.5f ", work_matrix.matrix[i][j]);
        }
        fprintf(file, "\n");
    }

    fclose(file);
}



Matrix* load_csv(const char* filename, int num_samples, int num_classes) {
    FILE* file = fopen(filename, "r");
    if (!file) {
        perror("Erreur lors de l'ouverture du fichier");
        return (Matrix*){NULL};
    }

    Matrix* mat = createMatrix(num_samples, num_classes);
    if (!mat->matrix) {
        fclose(file);
        return (Matrix*){NULL};
    }

    char buffer[TAILLE_MAX];
    int line = 0;
    char* ptr;
    char* endptr;

    for (; line < num_samples; line++) {
        if (!fgets(buffer, sizeof(buffer), file)) {
            fprintf(stderr, "Erreur: fin de fichier prématurée à la ligne %d\n", line+1);
            break;
        }

        ptr = buffer;
        int col = 0;
        
        while (col < num_classes && *ptr) {
            mat->matrix[line][col] = strtod(ptr, &endptr);
            
            if (ptr == endptr) {
                // Échec de conversion
                fprintf(stderr, "Erreur: valeur invalide à la ligne %d, colonne %d\n", line+1, col+1);
                mat->matrix[line][col] = 0.0; // Valeur par défaut
            }
            
            col++;
            ptr = endptr;
            
            // Passer la virgule
            if (*ptr == ',') ptr++;
        }

        if (col < num_classes) {
            fprintf(stderr, "Avertissement: ligne %d a seulement %d valeurs sur %d attendues\n", 
                    line+1, col, num_classes);
        }
    }

    if (line < num_samples) {
        fprintf(stderr, "Avertissement: seulement %d lignes lues sur %d attendues\n", line, num_samples);
        // Réajuster la taille de la matrice si nécessaire
        mat->row = line;
    }

    fclose(file);
    return mat;
}




Matrix* transpose(Matrix* mat) {
    Matrix* result = createMatrix(mat->col, mat->row);
    for (int i = 0; i < mat->row; i++) {
        for (int j = 0; j < mat->col; j++) {
            result->matrix[j][i] = mat->matrix[i][j];
        }
    }
    return result;
}
Matrix* subtract(Matrix* A, Matrix* B) {
    Matrix* result = createMatrix(A->row, A->col);
    for (int i = 0; i < A->row; i++) {
        for (int j = 0; j < A->col; j++) {
            result->matrix[i][j] = A->matrix[i][j] - B->matrix[i][j];
        }
    }
    return result;
}
Matrix* sum_columns(Matrix* mat) {
    Matrix* result = createMatrix(1, mat->col);
    for (int j = 0; j < mat->col; j++) {
        result->matrix[0][j] = 0.0;
        for (int i = 0; i < mat->row; i++) {
            result->matrix[0][j] += mat->matrix[i][j];
        }
    }
    return result;
}


void add_bias(Matrix* mat, Matrix* bias) {
    for (int i = 0; i < mat->row; i++) {
        for (int j = 0; j < mat->col; j++) {
            mat->matrix[i][j] += bias->matrix[0][j];
        }
    }
}

//Debut Parrallelisation sans compression de la matrice 

void* normalizeRows(void* arg) {
    ThreadData* data = (ThreadData*)arg;
    
    // Précalculer les racines carrées des degrés pour éviter les recalculs
    float* sqrt_degrees = (float*)malloc(data->adjMatrix->row * sizeof(float));
    if (!sqrt_degrees) {
        fprintf(stderr, "Erreur d'allocation mémoire pour sqrt_degrees\n");
        pthread_exit(NULL);
    }
    
    // Calculer toutes les racines carrées en une seule fois
    for (int i = 0; i < data->adjMatrix->row; i++) {
        sqrt_degrees[i] = sqrtf(data->degreeMatrix->matrix[i][i]);
    }
    
    for (int i = data->thread_id; i < data->adjMatrix->row; i += NUM_THREADS) {
        float degree_i = sqrt_degrees[i];
        
        // Vérification de division par zéro une seule fois par ligne
        if (degree_i == 0) {
            fprintf(stderr, "Erreur: Division par zéro détectée pour le nœud %d\n", i);
            free(sqrt_degrees);
            pthread_exit(NULL);
        }
        
        for (int j = 0; j < data->adjMatrix->col; j++) {
            if (data->adjMatrix->matrix[i][j] > 0) {
                if (i == j) {
                    data->normalizedMatrix->matrix[i][j] = 1.0f;
                } else {
                    float degree_j = sqrt_degrees[j];
                    
                    // Vérification de division par zéro
                    if (degree_j == 0) {
                        fprintf(stderr, "Erreur: Division par zéro détectée pour le nœud %d\n", j);
                        free(sqrt_degrees);
                        pthread_exit(NULL);
                    }
                    
                    // Optimisation : éviter la division en utilisant la multiplication
                    float inv_product = 1.0f / (degree_i * degree_j);
                    data->normalizedMatrix->matrix[i][j] = 
                        data->adjMatrix->matrix[i][j] * inv_product;
                }
            }
        }
    }
    
    free(sqrt_degrees);
    pthread_exit(NULL);
}

Matrix* normalizeAdjacencyMatrix_parallel(Matrix* adjMatrix, Matrix* degreeMatrix) {
    // Vérification des dimensions
    if (adjMatrix->row != degreeMatrix->row || adjMatrix->col != degreeMatrix->col) {
        fprintf(stderr, "Erreur: Dimensions des matrices incompatibles\n");
        exit(EXIT_FAILURE);
    }

    // Création de la matrice résultat initialisée à zéro
    Matrix* normalizedMatrix = createMatrix(adjMatrix->row, adjMatrix->col);

    pthread_t threads[NUM_THREADS];
    ThreadData threadData[NUM_THREADS];

    // Lancement des threads avec distribution cyclique
    for (int t = 0; t < NUM_THREADS; t++) {
        threadData[t].adjMatrix = adjMatrix;
        threadData[t].degreeMatrix = degreeMatrix;
        threadData[t].normalizedMatrix = normalizedMatrix;
        threadData[t].thread_id = t;
        pthread_create(&threads[t], NULL, normalizeRows, &threadData[t]);
       
    }

    // Attente des threads
    for (int t = 0; t < NUM_THREADS; t++) {
       pthread_join(threads[t], NULL) ;
    }

    return normalizedMatrix;
}


void* multiplyThread(void* arg) {
    MulThreadData* data = (MulThreadData*)arg;
    
    // Vérifier que le thread a du travail à faire
    if (data->start_row >= data->end_row) {
        pthread_exit(NULL);
    }
    
    // Optimisation : traiter les blocs dans un ordre favorable au cache
    for (int ii = data->start_row; ii < data->end_row; ii += BLOCK_SIZE) {
        for (int kk = 0; kk < data->mat1->col; kk += BLOCK_SIZE) {
            for (int jj = 0; jj < data->result->col; jj += BLOCK_SIZE) {
                // Définir les limites du bloc pour éviter les débordements
                int i_max = (ii + BLOCK_SIZE < data->end_row) ? ii + BLOCK_SIZE : data->end_row;
                int j_max = (jj + BLOCK_SIZE < data->result->col) ? jj + BLOCK_SIZE : data->result->col;
                int k_max = (kk + BLOCK_SIZE < data->mat1->col) ? kk + BLOCK_SIZE : data->mat1->col;

                // Calcul du produit pour le bloc courant avec ordre optimisé
                for (int i = ii; i < i_max; i++) {
                    for (int k = kk; k < k_max; k++) {
                        // Charger une seule fois la valeur mat1[i][k]
                        float mat1_ik = data->mat1->matrix[i][k];
                        
                        // Éviter les calculs inutiles si la valeur est nulle
                        if (mat1_ik == 0.0f) continue;
                        
                        // Vectorisation manuelle pour améliorer les performances
                        int j = jj;
                        // Traitement par groupe de 4 pour optimiser le cache et permettre la vectorisation
                        for (; j + 3 < j_max; j += 4) {
                            float *result_ptr = &data->result->matrix[i][j];
                            float *mat2_ptr = &data->mat2->matrix[k][j];
                            
                            result_ptr[0] += mat1_ik * mat2_ptr[0];
                            result_ptr[1] += mat1_ik * mat2_ptr[1];
                            result_ptr[2] += mat1_ik * mat2_ptr[2];
                            result_ptr[3] += mat1_ik * mat2_ptr[3];
                        }
                        // Traitement des éléments restants
                        for (; j < j_max; j++) {
                            data->result->matrix[i][j] += mat1_ik * data->mat2->matrix[k][j];
                        }
                    }
                }
            }
        }
    }
    
    pthread_exit(NULL);
}

Matrix* multiplyMatricesParallel(Matrix* mat1, Matrix* mat2) {
    // Vérification des dimensions
    if (mat1->col != mat2->row) {
        fprintf(stderr, "Erreur: Les dimensions des matrices ne permettent pas la multiplication.\n");
        exit(EXIT_FAILURE);
    }
    
    // Vérifications supplémentaires
    if (mat1->row == 0 || mat2->col == 0 || mat1->col == 0) {
        fprintf(stderr, "Erreur: Matrice vide détectée\n");
        exit(EXIT_FAILURE);
    }
    
    // Création de la matrice résultat initialisée à zéro
    Matrix* result = createMatrix(mat1->row, mat2->col);
    if (result == NULL || result->matrix == NULL) {
        fprintf(stderr, "Erreur: Échec de création de la matrice résultat\n");
        exit(EXIT_FAILURE);
    }
    
    pthread_t threads[NUM_THREADS];
    MulThreadData thread_data[NUM_THREADS];
    
    // Calcul optimisé de la charge par thread
    int rows_per_thread = mat1->row / NUM_THREADS;
    int remaining_rows = mat1->row % NUM_THREADS;
    
    int start_row = 0;
    int active_threads = 0;
    
    for (int i = 0; i < NUM_THREADS && start_row < mat1->row; i++) {
        thread_data[i].mat1 = mat1;
        thread_data[i].mat2 = mat2;
        thread_data[i].result = result;
        thread_data[i].start_row = start_row;
        
        // Répartition équitable avec distribution des lignes restantes
        int end_row = start_row + rows_per_thread + (i < remaining_rows ? 1 : 0);
        end_row = (end_row > mat1->row) ? mat1->row : end_row; // Éviter le débordement
        thread_data[i].end_row = end_row;
        
        // Créer le thread seulement s'il y a du travail
        if (start_row < end_row) {
            int result_create = pthread_create(&threads[i], NULL, multiplyThread, &thread_data[i]);
            if (result_create != 0) {
                fprintf(stderr, "Erreur: Échec de création du thread %d\n", i);
                exit(EXIT_FAILURE);
            }
            active_threads++;
        }
        
        start_row = end_row;
    }
    
    // Attendre seulement les threads actifs
    for (int i = 0; i < active_threads; i++) {
        int result_join = pthread_join(threads[i], NULL);
        if (result_join != 0) {
            fprintf(stderr, "Erreur: Échec d'attente du thread %d\n", i);
        }
    }
    
    return result;
}



void* add_bias_thread(void* arg) {
    BiaisThreadData* data = (BiaisThreadData*)arg;
    
    for (int i = data->thread_id; i < data->mat->row; i += NUM_THREADS) {
        for (int j = 0; j < data->mat->col; j++) {
            data->mat->matrix[i][j] += data->bias->matrix[0][j];
        }
    }
    return NULL;
}

void add_bias_parallel(Matrix* mat, Matrix* bias) {
    pthread_t threads[NUM_THREADS];
    BiaisThreadData thread_data[NUM_THREADS];

    // Création des threads avec répartition cyclique
    for (int i = 0; i < NUM_THREADS; i++) {
        thread_data[i] = (BiaisThreadData){
            .mat = mat,
            .bias = bias,
            .thread_id = i,
        };
        
        pthread_create(&threads[i], NULL, add_bias_thread, &thread_data[i]);
    }

    // Attente des threads
    for (int i = 0; i < NUM_THREADS; i++) {
       pthread_join(threads[i], NULL);
    }
}

void* subtract_thread(void* arg) {
    MuliplyThreadData* data = (MuliplyThreadData*)arg;
    
    for (int i = data->thread_id; i < data->mat1->row; i += NUM_THREADS) {
        for (int j = 0; j < data->mat1->col; j++) {
            data->result->matrix[i][j] = data->mat1->matrix[i][j] - data->mat2->matrix[i][j];
        }
    }
    
    pthread_exit(NULL);
}

Matrix* subtract_parallel(Matrix* A, Matrix* B) {
    // Vérification des dimensions
    if (A->row != B->row || A->col != B->col) {
        fprintf(stderr, "Erreur: Dimensions incompatibles pour la soustraction\n");
        exit(EXIT_FAILURE);
    }

    Matrix* result = createMatrix(A->row, A->col);
    pthread_t threads[NUM_THREADS];
    MuliplyThreadData thread_data[NUM_THREADS];

    for (int i = 0; i < NUM_THREADS; i++) {
        thread_data[i] = (MuliplyThreadData){
            .mat1 = A,
            .mat2 = B,
            .result = result,
            .thread_id = i,
        };
        
        pthread_create(&threads[i], NULL, subtract_thread, &thread_data[i]);
    }

    // Attente des threads
    for (int i = 0; i < NUM_THREADS; i++) {
        pthread_join(threads[i], NULL);
    }
    
    return result;
}

void* transpose_thread(void* arg) {
    TransposeThreadData* data = (TransposeThreadData*)arg;
    
    for (int i = data->thread_id; i < data->mat->row; i += NUM_THREADS) {
        for (int j = 0; j < data->mat->col; j++) {
            data->result->matrix[j][i] = data->mat->matrix[i][j];
        }
    }
    return NULL;
}

Matrix* transpose_parallel(Matrix* mat) {
    // Création de la matrice résultat
    Matrix* result = createMatrix(mat->col, mat->row);
    if (result->matrix == NULL) {
        fprintf(stderr, "Erreur d'allocation mémoire\n");
        return result;
    }

    pthread_t threads[NUM_THREADS];
    TransposeThreadData thread_data[NUM_THREADS];

    for (int i = 0; i < NUM_THREADS; i++) {
        thread_data[i] = (TransposeThreadData){
            .mat = mat,
            .result = result,
            .thread_id = i,
        };
        pthread_create(&threads[i], NULL, transpose_thread, &thread_data[i]);
       
    }

    // Attente des threads
    for (int i = 0; i < NUM_THREADS; i++) {
        pthread_join(threads[i], NULL);
    }

    return result;
}

void* sum_columns_thread(void* arg) {
    SumColumnThreadData* data = (SumColumnThreadData*)arg;
    
    for (int j = data->thread_id; j < data->mat->col; j += NUM_THREADS) {
        float sum = 0.0;
        for (int i = 0; i < data->mat->row; i++) {
            sum += data->mat->matrix[i][j];
        }
        data->result->matrix[0][j] = sum;
    }
    return NULL;
}

// Fonction principale avec répartition cyclique
Matrix* sum_columns_parallel(Matrix* mat) {
    // Création de la matrice résultat (vecteur ligne)
    Matrix* result = createMatrix(1, mat->col);
    if (result->matrix == NULL) {
        fprintf(stderr, "Erreur d'allocation mémoire\n");
        return result;
    }

    pthread_t threads[NUM_THREADS];
    SumColumnThreadData thread_data[NUM_THREADS];

    // Création des threads avec répartition cyclique des colonnes
    for (int i = 0; i < NUM_THREADS; i++) {
        thread_data[i] = (SumColumnThreadData){
            .mat = mat,
            .result = result,
            .thread_id = i,
        };
        pthread_create(&threads[i], NULL, sum_columns_thread, &thread_data[i]);
         
    }

    // Attente des threads
    for (int i = 0; i < NUM_THREADS; i++) {
        if (pthread_join(threads[i], NULL) != 0) {
            perror("Erreur attente thread somme colonnes");
        }
    }

    return result;
}
// Fin Parrallelisation sans compression de la matrice 


// Fonction pour convertir une matrice dense en CSR
SparseMatrixCSR* dense_to_csr(Matrix* dense) {
    int nnz = 0;
    for (int i = 0; i < dense->row; i++) {
        for (int j = 0; j < dense->col; j++) {
            if (dense->matrix[i][j] != 0.0L) {
                nnz++;
            }
        }
    }

    // Initialiser la structure CSR
    SparseMatrixCSR* csr = (SparseMatrixCSR*)malloc(sizeof(SparseMatrixCSR));
    if (csr == NULL) {
        fprintf(stderr, "Erreur d'allocation mémoire pour la structure CSR\n");
        exit(EXIT_FAILURE);
    }
    csr->values = (float*)malloc(nnz * sizeof(float));
    csr->col_indices = (int*)malloc(nnz * sizeof(int));
    csr->row_ptr = (int*)malloc((dense->row + 1) * sizeof(int));
    csr->row = dense->row;
    csr->col = dense->col;
    csr->nnz = nnz;

    int count = 0;
    csr->row_ptr[0] = 0;
    for (int i = 0; i < dense->row; i++) {
        for (int j = 0; j < dense->col; j++) {
            if (dense->matrix[i][j] != 0.0L) {
                csr->values[count] = dense->matrix[i][j];
                csr->col_indices[count] = j;
                count++;
            }
        }
        csr->row_ptr[i + 1] = count;
    }

    return csr;
}

Matrix* csr_dense_multiply(SparseMatrixCSR *A, Matrix *B)
{
    if (A->col != B->row)
    {
        printf("Erreur : dimensions incompatibles pour la multiplication\n");
        exit(EXIT_FAILURE);
    }

    Matrix* result = createMatrix(A->row, B->col);
    
    const int *row_ptr = A->row_ptr;
    const int *col_indices = A->col_indices;
    const float *values = A->values;
    const int B_cols = B->col;

    for (int i = 0; i < A->row; i++)
    {
        const int row_start = row_ptr[i];
        const int row_end = row_ptr[i + 1];
        float *result_row = result->matrix[i];

        for (int idx = row_start; idx < row_end; idx++)
        {
            const int col_A = col_indices[idx];
            const float val_A = values[idx];
            const float *B_row = B->matrix[col_A];

            // Déroulage de boucle par blocs de 4
            int j = 0;
            for (; j <= B_cols - 4; j += 4)
            {
                result_row[j]     += val_A * B_row[j];
                result_row[j + 1] += val_A * B_row[j + 1];
                result_row[j + 2] += val_A * B_row[j + 2];
                result_row[j + 3] += val_A * B_row[j + 3];
            }
            
            // Traiter les éléments restants
            for (; j < B_cols; j++)
            {
                result_row[j] += val_A * B_row[j];
            }
        }
    }

    return result;
}


// void* csr_dense_multiply_thread(void* arg) {
//     CSRThreadData* data = (CSRThreadData*)arg;
    
//     // Pour chaque ligne de A dans la plage attribuée
//     for (int i = data->start_row; i < data->end_row; i++) {
//         int row_start = data->A->row_ptr[i];
//         int row_end = data->A->row_ptr[i + 1];
        
//         // Si la ligne est vide, passer à la suivante
//         if (row_start == row_end) continue;

//         // Parcours par blocs des colonnes de B
//         for (int jj = 0; jj < data->B->col; jj += BLOCK_SIZE) {
//             int j_max = (jj + BLOCK_SIZE < data->B->col) ? jj + BLOCK_SIZE : data->B->col;

//             // Parcourir les éléments non nuls de la ligne i
//             for (int idx = row_start; idx < row_end; idx++) {
//                 int col_A = data->A->col_indices[idx];
//                 float val_A = data->A->values[idx];

//                 // Accès vectorisé aux colonnes consécutives de B
//                 // Cette boucle est plus cache-friendly
//                 for (int j = jj; j < j_max; j++) {
//                     data->result->matrix[i][j] += val_A * data->B->matrix[col_A][j];
//                 }
//             }
//         }
//     }
    
//     pthread_exit(NULL);
// }

// Matrix* csr_dense_multiply_parallel(SparseMatrixCSR* A, Matrix* B) {
//     // Vérification des dimensions
//     if (A->col != B->row) {
//         fprintf(stderr, "Erreur : dimensions incompatibles pour la multiplication\n");
//         exit(EXIT_FAILURE);
//     }

//     // Création de la matrice résultat initialisée à 0
//     Matrix* result = createMatrix(A->row, B->col);
    
//     pthread_t threads[NUM_THREADS];
//     CSRThreadData thread_data[NUM_THREADS];
    
//     // Calcul de la charge par thread basé sur le nombre de lignes
//     int rows_per_thread = A->row / NUM_THREADS;
//     int remaining_rows = A->row % NUM_THREADS;
    
//     int start_row = 0;
//     for (int i = 0; i < NUM_THREADS; i++) {
//         thread_data[i].A = A;
//         thread_data[i].B = B;
//         thread_data[i].result = result;
//         thread_data[i].start_row = start_row;
        
//         // Répartition équitable avec distribution des lignes restantes
//         int end_row = start_row + rows_per_thread + (i < remaining_rows ? 1 : 0);
//         thread_data[i].end_row = end_row;
        
//         // Créer le thread uniquement s'il y a des lignes à traiter
//         if (start_row < end_row) {
//             pthread_create(&threads[i], NULL, csr_dense_multiply_thread, &thread_data[i]);
//         }
        
//         start_row = end_row;
//     }
    
//     // Attente des threads (seulement ceux qui ont été créés)
//     for (int i = 0; i < NUM_THREADS && thread_data[i].start_row < thread_data[i].end_row; i++) {
//         pthread_join(threads[i], NULL);
//     }
    
//     return result;
// }



// // Fonction pour calculer la répartition des blocs basée sur les éléments non nuls
// void calculate_balanced_blocks(SparseMatrixCSR *A, BlockInfo *blocks, int num_threads)
// {
//     // Calculer le nombre total d'éléments non nuls
//     int total_nnz = A->nnz;
//     int target_nnz_per_thread = total_nnz / num_threads;
    
//     int current_thread = 0;
//     int current_nnz = 0;
//     int start_row = 0;
    
//     blocks[0].start_row = 0;
    
//     for (int i = 0; i < A->row; i++)
//     {
//         int row_nnz = A->row_ptr[i + 1] - A->row_ptr[i];
//         current_nnz += row_nnz;
        
//         // Si on a atteint le nombre cible d'éléments non nuls ou si on est au dernier thread
//         if ((current_nnz >= target_nnz_per_thread && current_thread < num_threads - 1) || 
//             i == A->row - 1)
//         {
//             blocks[current_thread].end_row = i + 1;
//             blocks[current_thread].nnz_count = current_nnz;
            
//             if (current_thread < num_threads - 1)
//             {
//                 current_thread++;
//                 blocks[current_thread].start_row = i + 1;
//                 current_nnz = 0;
//             }
//         }
//     }
    
//     // S'assurer que tous les threads ont des blocs valides
//     for (int t = current_thread + 1; t < num_threads; t++)
//     {
//         blocks[t].start_row = A->row;
//         blocks[t].end_row = A->row;
//         blocks[t].nnz_count = 0;
//     }
// }

// // Version alternative avec parallélisation hybride (blocs + colonnes)
// void* csr_dense_multiply_thread(void *arg)
// {
//     CSRMultiplyThread *data = (CSRMultiplyThread *)arg;
//     SparseMatrixCSR *A = data->A;
//     Matrix *B = data->B;
//     Matrix *result = data->result;
//     BlockInfo block = data->block;
    
//     const int *row_ptr = A->row_ptr;
//     const int *col_indices = A->col_indices;
//     const float *values = A->values;
//     const int B_cols = B->col;
    
//     // Traitement par blocs de colonnes pour optimiser le cache
//     for (int col_block = 0; col_block < B_cols; col_block += BLOCK_SIZE)
//     {
//         int col_end = (col_block + BLOCK_SIZE < B_cols) ? col_block + BLOCK_SIZE : B_cols;
        
//         // Traitement du bloc de lignes assigné
//         for (int i = block.start_row; i < block.end_row; i++)
//         {
//             const int row_start = row_ptr[i];
//             const int row_end = row_ptr[i + 1];
//             float *result_row = result->matrix[i];
            
//             for (int idx = row_start; idx < row_end; idx++)
//             {
//                 const int col_A = col_indices[idx];
//                 const float val_A = values[idx];
//                 const float *B_row = B->matrix[col_A];
                
//                 // Traiter seulement le bloc de colonnes courant
//                 for (int j = col_block; j < col_end; j++)
//                 {
//                     result_row[j] += val_A * B_row[j];
//                 }
//             }
//         }
//     }
    
//     pthread_exit(NULL);
// }

// Matrix* csr_dense_multiply_parallel(SparseMatrixCSR *A, Matrix *B)
// {
//     if (A->col != B->row)
//     {
//         fprintf(stderr, "Erreur: Dimensions incompatibles pour la multiplication.\n");
//         exit(EXIT_FAILURE);
//     }
    
//     Matrix* result = createMatrix(A->row, B->col);
    
//     BlockInfo blocks[NUM_THREADS];
//     calculate_balanced_blocks(A, blocks, NUM_THREADS);
    
//     pthread_t threads[NUM_THREADS];
//     CSRMultiplyThread threadData[NUM_THREADS];
    
//     for (int t = 0; t < NUM_THREADS; t++)
//     {
//         threadData[t].A = A;
//         threadData[t].B = B;
//         threadData[t].result = result;
//         threadData[t].thread_id = t;
//         threadData[t].block = blocks[t];
//         pthread_create(&threads[t], NULL, csr_dense_multiply_thread, &threadData[t]);
//     }
    
//     for (int t = 0; t < NUM_THREADS; t++)
//     {
//         pthread_join(threads[t], NULL);
//     }
    
//     return result;
// }


void* csr_dense_multiply_thread(void *arg)
{
    CSRMultiplyThreadData *data = (CSRMultiplyThreadData *)arg;
    SparseMatrixCSR *A = data->A;
    Matrix *B = data->B;
    Matrix *result = data->result;
    int thread_id = data->thread_id;

    // Sauts cycliques sur les lignes
    for (int i = thread_id; i < A->row; i += NUM_THREADS)
    {
        int row_start = A->row_ptr[i];
        int row_end = A->row_ptr[i + 1];

        for (int idx = row_start; idx < row_end; idx++)
        {
            int col_A = A->col_indices[idx];
            float val_A = A->values[idx];

            // Produit avec chaque colonne de B
            for (int j = 0; j < B->col; j++)
            {
                result->matrix[i][j] += val_A * B->matrix[col_A][j];
            }
        }
    }

    pthread_exit(NULL);
}

Matrix* csr_dense_multiply_parallel(SparseMatrixCSR *A, Matrix *B)
{
    if (A->col != B->row)
    {
        fprintf(stderr, "Erreur: Dimensions incompatibles pour la multiplication.\n");
        exit(EXIT_FAILURE);
    }

    // Créer la matrice résultat
    Matrix* result = createMatrix(A->row, B->col);

    pthread_t threads[NUM_THREADS];
    CSRMultiplyThreadData threadData[NUM_THREADS];

    for (int t = 0; t < NUM_THREADS; t++)
    {
        threadData[t].A = A;
        threadData[t].B = B;
        threadData[t].result = result;
        threadData[t].thread_id = t;
        pthread_create(&threads[t], NULL, csr_dense_multiply_thread, &threadData[t]);
    }

    for (int t = 0; t < NUM_THREADS; t++)
    {
        pthread_join(threads[t], NULL);
    }

    return result;
}

/// CSC


// Fonction pour convertir une matrice dense en CSC

SparseMatrixCSC* dense_to_csc(Matrix* dense) {
    int nnz = 0;

    // 1. Compter le nombre d'éléments non nuls
    for (int j = 0; j < dense->col; j++) { // On parcourt par colonne (logique CSC)
        for (int i = 0; i < dense->row; i++) {
            if (dense->matrix[i][j] != 0.0L) {
                nnz++;
            }
        }
    }

    // 2. Initialiser la structure CSC
    SparseMatrixCSC* csc = (SparseMatrixCSC*)malloc(sizeof(SparseMatrixCSC));
    csc->values = (float*)malloc(nnz * sizeof(float));
    csc->row_indices = (int*)malloc(nnz * sizeof(int));
    csc->col_ptr = (int*)malloc((dense->col + 1) * sizeof(int));
    csc->row = dense->row;
    csc->col = dense->col;
    csc->nnz = nnz;

    int count = 0;
    csc->col_ptr[0] = 0;

    // 3. Remplir values[], row_indices[], col_ptr[]
    for (int j = 0; j < dense->col; j++) { // Parcourir par colonne
        for (int i = 0; i < dense->row; i++) {
            if (dense->matrix[i][j] != 0.0L) {
                csc->values[count] = dense->matrix[i][j]; // Valeur non nulle
                csc->row_indices[count] = i;              // Indice de ligne
                count++;
            }
        }
        csc->col_ptr[j + 1] = count; // Le pointeur pour colonne j+1
    }

    return csc;
}

Matrix* csc_dense_multiply(SparseMatrixCSC *A, Matrix *B)
{
    if (A->col != B->row)
    {
        printf("Erreur : dimensions incompatibles pour la multiplication\n");
        exit(EXIT_FAILURE);
    }

    Matrix* result = createMatrix(A->row, B->col);
    
    const int *col_ptr = A->col_ptr;
    const int *row_indices = A->row_indices;
    const float *values = A->values;
    const int B_cols = B->col;

    for (int j = 0; j < A->col; j++)
    {
        const int col_start = col_ptr[j];
        const int col_end = col_ptr[j + 1];
        const float *B_row_j = B->matrix[j];

        for (int idx = col_start; idx < col_end; idx++)
        {
            const int row_A = row_indices[idx];
            const float val_A = values[idx];
            float *result_row = result->matrix[row_A];

            // Déroulage de boucle par blocs de 4
            int k = 0;
            for (; k <= B_cols - 4; k += 4)
            {
                result_row[k]     += val_A * B_row_j[k];
                result_row[k + 1] += val_A * B_row_j[k + 1];
                result_row[k + 2] += val_A * B_row_j[k + 2];
                result_row[k + 3] += val_A * B_row_j[k + 3];
            }
            
            // Traiter les éléments restants
            for (; k < B_cols; k++)
            {
                result_row[k] += val_A * B_row_j[k];
            }
        }
    }

    return result;
}


// void* csc_dense_multiply_thread(void* arg) {
//     CSCThreadData* data = (CSCThreadData*)arg;
    
//     // Parcours par blocs de toutes les colonnes de B
//     for (int kk = 0; kk < data->B->col; kk += BLOCK_SIZE) {
//         int k_max = (kk + BLOCK_SIZE < data->B->col) ? kk + BLOCK_SIZE : data->B->col;

//         // Pour chaque colonne de A dans la plage attribuée (format CSC)
//         for (int j = data->start_col; j < data->end_col; j++) {
//             int col_start = data->A->col_ptr[j];
//             int col_end = data->A->col_ptr[j + 1];

//             // Parcourir les éléments non nuls de la colonne j
//             for (int idx = col_start; idx < col_end; idx++) {
//                 int row_A = data->A->row_indices[idx];
//                 float val_A = data->A->values[idx];

//                 // Multiplication sur le bloc courant de colonnes de B
//                 for (int k = kk; k < k_max; k++) {
//                     data->result->matrix[row_A][k] += val_A * data->B->matrix[j][k];
//                 }
//             }
//         }
//     }
    
//     pthread_exit(NULL);
// }

// Matrix* csc_dense_multiply_parallel(SparseMatrixCSC* A, Matrix* B) {
//     // Vérification des dimensions
//     if (A->col != B->row) {
//         fprintf(stderr, "Erreur : dimensions incompatibles pour la multiplication\n");
//         exit(EXIT_FAILURE);
//     }

//     // Initialisation de la matrice résultat
//     Matrix* result = createMatrix(A->row, B->col);
    
//     pthread_t threads[NUM_THREADS];
//     CSCThreadData thread_data[NUM_THREADS];
    
//     // Calcul de la charge par thread (division des colonnes de A)
//     int cols_per_thread = A->col / NUM_THREADS;
//     int remaining_cols = A->col % NUM_THREADS;
    
//     int start_col = 0;
//     for (int i = 0; i < NUM_THREADS; i++) {
//         thread_data[i].A = A;
//         thread_data[i].B = B;
//         thread_data[i].result = result;
//         thread_data[i].start_col = start_col;
        
//         // Répartition équitable des colonnes de A
//         int end_col = start_col + cols_per_thread + (i < remaining_cols ? 1 : 0);
//         thread_data[i].end_col = end_col;
        
//         pthread_create(&threads[i], NULL, csc_dense_multiply_thread, &thread_data[i]);
        
//         start_col = end_col;
//     }
    
//     // Attente des threads
//     for (int i = 0; i < NUM_THREADS; i++) {
//         pthread_join(threads[i], NULL);
//     }
    
//     return result;
// }
// Thread worker avec verrous par ligne
// Fonction thread optimisée avec déroulage de boucle

// Thread worker : écrit uniquement dans sa propre partial_result
void* csc_dense_multiply_thread(void *arg)
{
    CSCMultiplyThreadData *data = (CSCMultiplyThreadData *)arg;
    SparseMatrixCSC *A = data->A;
    Matrix *B = data->B;
    Matrix *partial_result = data->partial_result;
    int thread_id = data->thread_id;

    // Sauts cycliques sur les colonnes
    for (int j = thread_id; j < A->col; j += NUM_THREADS)
    {
        int col_start = A->col_ptr[j];
        int col_end = A->col_ptr[j + 1];

        for (int idx = col_start; idx < col_end; idx++)
        {
            int row_A = A->row_indices[idx];
            float val_A = A->values[idx];

            // Produit avec chaque colonne de B
            for (int k = 0; k < B->col; k++)
            {
                partial_result->matrix[row_A][k] += val_A * B->matrix[j][k];
            }
        }
    }

    pthread_exit(NULL);
}

// Fonction principale avec réduction finale
Matrix* csc_dense_multiply_parallel(SparseMatrixCSC *A, Matrix *B)
{
    if (A->col != B->row)
    {
        fprintf(stderr, "Erreur : dimensions incompatibles pour la multiplication.\n");
        exit(EXIT_FAILURE);
    }

    Matrix* result = createMatrix(A->row, B->col);

    pthread_t threads[NUM_THREADS];
    CSCMultiplyThreadData threadData[NUM_THREADS];

    // Créer des matrices partielles pour chaque thread
    Matrix* partial_results[NUM_THREADS];
    for (int t = 0; t < NUM_THREADS; t++)
    {
        partial_results[t] = createMatrix(A->row, B->col);

        threadData[t].A = A;
        threadData[t].B = B;
        threadData[t].partial_result = partial_results[t];
        threadData[t].thread_id = t;
        pthread_create(&threads[t], NULL, csc_dense_multiply_thread, &threadData[t]);
    }

    for (int t = 0; t < NUM_THREADS; t++)
    {
        pthread_join(threads[t], NULL);
    }

    // Réduction : additionner les matrices partielles
    for (int t = 0; t < NUM_THREADS; t++)
    {
        for (int i = 0; i < A->row; i++)
        {
            for (int j = 0; j < B->col; j++)
            {
                result->matrix[i][j] += partial_results[t]->matrix[i][j];
            }
        }
    }

    // Libérer la mémoire des partial_results
    for (int t = 0; t < NUM_THREADS; t++)
    {
        for (int i = 0; i < A->row; i++)
        {
            free(partial_results[t]->matrix[i]);
        }
        free(partial_results[t]->matrix);
    }

    return result;
}


// Fonction Dropout
void apply_dropout(Matrix* mat, float rate) {
    srand(time(NULL));  // Initialisation du générateur aléatoire

    for (int i = 0; i < mat->row; i++) {
        for (int j = 0; j < mat->col; j++) {
            float rand_val = (float)rand() / RAND_MAX;  // Nombre aléatoire [0,1]

            if (rand_val < rate) {
                mat->matrix[i][j] = 0;  //  Désactivation du neurone
            } else {
                mat->matrix[i][j] /= (1.0 - rate);  //  Normalisation
            }
        }
    }
}


// Fonction exécutée par chaque thread pour remplir une partie de la matrice
void* fillAdjacencyMatrix(void* arg) {
    ThreadDataAdj* data = (ThreadDataAdj*)arg;
    
    // Distribution cyclique des arêtes entre les threads
int num_edges = (data->graph->number_of_edges[0] << 8) | data->graph->number_of_edges[1];
for (int i = data->thread_id; i < num_edges; i += NUM_THREADS) {
    int src = (data->graph->edges[i].src[0] << 8) | data->graph->edges[i].src[1];
    int dest = (data->graph->edges[i].dest[0] << 8) | data->graph->edges[i].dest[1];
        data->adjMatrix->matrix[src][dest] = 1.0;
        data->adjMatrix->matrix[dest][src] = 1.0; // Pour graphe non orienté
    }
    
    pthread_exit(NULL);
}

// Fonction parallèle pour créer et initialiser la matrice d'adjacence
Matrix* createAdjacencyMatrix_parallel(Graph* graph) {
int num_nodes = (graph->number_of_nodes[0] << 8) | graph->number_of_nodes[1];
Matrix* adjMatrix = createMatrix(num_nodes, num_nodes);
    if (adjMatrix->matrix == NULL) {
        fprintf(stderr, "Erreur d'allocation mémoire pour la matrice d'adjacence\n");
        exit(EXIT_FAILURE);
    }
    
    pthread_t threads[NUM_THREADS];
    ThreadDataAdj threadData[NUM_THREADS];

    // Lancement des threads avec distribution cyclique des arêtes
    for (int t = 0; t < NUM_THREADS; t++) {
        threadData[t].graph = graph;
        threadData[t].adjMatrix = adjMatrix;
        threadData[t].thread_id = t;
        pthread_create(&threads[t], NULL, fillAdjacencyMatrix, &threadData[t]);
    }

    // Attente des threads
    for (int t = 0; t < NUM_THREADS; t++) {
        pthread_join(threads[t], NULL);
    }

    return adjMatrix;
}


// Fonction exécutée par chaque thread
void* addIdentityThread(void* arg) {
    ThreadDataAddIdentity* data = (ThreadDataAddIdentity*)arg;
    
    // Distribution cyclique des lignes entre les threads
    for (int i = data->thread_id; i < data->adjacency->row; i += NUM_THREADS) {
        for (int j = 0; j < data->adjacency->col; j++) {
            data->result->matrix[i][j] = data->adjacency->matrix[i][j];
            if (i == j) {
                data->result->matrix[i][j] += 1.0;  // Ajout de l'identité sur la diagonale
            }
        }
    }
    
    pthread_exit(NULL);
}

// Fonction parallèle pour ajouter la matrice identité
Matrix* add_identity_to_adjacency_parallel(Matrix* adjacency) {
    if (adjacency->row != adjacency->col) {
        fprintf(stderr, "Erreur : La matrice d'adjacence doit être carrée !\n");
        exit(EXIT_FAILURE);
    }

    Matrix* result = createMatrix(adjacency->row, adjacency->col);
    if (result == NULL) {
        fprintf(stderr, "Erreur d'allocation mémoire pour la matrice résultat\n");
        exit(EXIT_FAILURE);
    }

    pthread_t threads[NUM_THREADS];
    ThreadDataAddIdentity threadData[NUM_THREADS];

    // Lancement des threads avec distribution cyclique des lignes
    for (int t = 0; t < NUM_THREADS; t++) {
        threadData[t].adjacency = adjacency;
        threadData[t].result = result;
        threadData[t].thread_id = t;
        pthread_create(&threads[t], NULL, addIdentityThread, &threadData[t]);
    }

    // Attente des threads
    for (int t = 0; t < NUM_THREADS; t++) {
        pthread_join(threads[t], NULL);
    }

    return result;
}


void* fillFeaturesThread(void* arg) {
    ThreadDataFeatures* data = (ThreadDataFeatures*)arg;
    
    for (int i = data->thread_id; i < data->features_matrix->row; i += NUM_THREADS) {
        for (int j = 0; j < data->features_matrix->col; j++) {
            data->features_matrix->matrix[i][j] = data->graph->nodes[i].features[j];
        }
    }
    
    pthread_exit(NULL);
}

Matrix* createFeatureMatrix_parallel(Graph* graph) {
    if (graph->number_of_nodes == 0 || graph->nodes[0].num_features == 0) {
        fprintf(stderr, "Erreur: Aucun noeud ou feature détecté\n");
        exit(EXIT_FAILURE);
    }

int num_nodes = (graph->number_of_nodes[0] << 8) | graph->number_of_nodes[1];
Matrix* features_matrix = createMatrix(num_nodes, graph->nodes[0].num_features);
    if (features_matrix->matrix == NULL) {
        fprintf(stderr, "Erreur d'allocation mémoire pour la matrice de features\n");
        exit(EXIT_FAILURE);
    }

    pthread_t threads[NUM_THREADS];
    ThreadDataFeatures threadData[NUM_THREADS];

    for (int t = 0; t < NUM_THREADS; t++) {
        threadData[t].graph = graph;
        threadData[t].features_matrix = features_matrix;
        threadData[t].thread_id = t;
        pthread_create(&threads[t], NULL, fillFeaturesThread, &threadData[t]);
    }

    for (int t = 0; t < NUM_THREADS; t++) {
        pthread_join(threads[t], NULL);
    }

    return features_matrix;
}


void* computeDegreeThread(void* arg) {
    ThreadDataDegree* data = (ThreadDataDegree*)arg;
    
    for (int i = data->thread_id; i < data->adjacente->row; i += NUM_THREADS) {
        float degree = 0;
        for (int j = 0; j < data->adjacente->col; j++) {
            degree += data->adjacente->matrix[i][j];
        }
        data->degreeMatrix->matrix[i][i] = degree;
    }
    
    pthread_exit(NULL);
}

Matrix* createDegreeMatrix_parallel(Matrix* adjacente) {
    Matrix* degreeMatrix = createMatrix(adjacente->row, adjacente->col);
    if (degreeMatrix->matrix == NULL) {
        fprintf(stderr, "Erreur d'allocation mémoire pour la matrice de degré\n");
        exit(EXIT_FAILURE);
    }

    pthread_t threads[NUM_THREADS];
    ThreadDataDegree threadData[NUM_THREADS];

    for (int t = 0; t < NUM_THREADS; t++) {
        threadData[t].adjacente = adjacente;
        threadData[t].degreeMatrix = degreeMatrix;
        threadData[t].thread_id = t;
        pthread_create(&threads[t], NULL, computeDegreeThread, &threadData[t]);
    }

    for (int t = 0; t < NUM_THREADS; t++) {
        pthread_join(threads[t], NULL);
    }

    return degreeMatrix;
}




// Fonction pour compter les NNZ par ligne
void* countNNZThread(void* arg) {
    ThreadDataCSR* data = (ThreadDataCSR*)arg;
    
    for (int i = data->thread_id; i < data->dense->row; i += NUM_THREADS) {
        data->nnz_per_row[i] = 0;
        for (int j = 0; j < data->dense->col; j++) {
            if (data->dense->matrix[i][j] != 0.0L) {
                data->nnz_per_row[i]++;
            }
        }
    }
    
    pthread_exit(NULL);
}

// Fonction pour remplir la structure CSR
void* fillCSRThread(void* arg) {
    ThreadDataFillCSR* data = (ThreadDataFillCSR*)arg;
    
    for (int i = data->thread_id; i < data->dense->row; i += NUM_THREADS) {
        int offset = data->row_offsets[i];
        for (int j = 0; j < data->dense->col; j++) {
            if (data->dense->matrix[i][j] != 0.0L) {
                data->csr->values[offset] = data->dense->matrix[i][j];
                data->csr->col_indices[offset] = j;
                offset++;
            }
        }
    }
    
    pthread_exit(NULL);
}

// Fonction parallèle pour convertir une matrice dense en CSR
SparseMatrixCSR* dense_to_csr_parallel(Matrix* dense) {
    // Phase 1: Compter le nombre total de non-zéros (NNZ) et par ligne
    int* nnz_per_row = (int*)calloc(dense->row, sizeof(int));
    if (nnz_per_row == NULL) {
        fprintf(stderr, "Erreur d'allocation mémoire pour nnz_per_row\n");
        exit(EXIT_FAILURE);
    }

    pthread_t count_threads[NUM_THREADS];
    ThreadDataCSR count_data[NUM_THREADS];

    // Compter les NNZ par ligne en parallèle
    for (int t = 0; t < NUM_THREADS; t++) {
        count_data[t].dense = dense;
        count_data[t].nnz_per_row = nnz_per_row;
        count_data[t].thread_id = t;
        pthread_create(&count_threads[t], NULL, countNNZThread, &count_data[t]);
    }

    for (int t = 0; t < NUM_THREADS; t++) {
        pthread_join(count_threads[t], NULL);
    }

    // Calculer le NNZ total et les offsets de ligne
    int nnz = 0;
    int* row_offsets = (int*)malloc((dense->row + 1) * sizeof(int));
    row_offsets[0] = 0;
    
    for (int i = 0; i < dense->row; i++) {
        nnz += nnz_per_row[i];
        row_offsets[i + 1] = row_offsets[i] + nnz_per_row[i];
    }

    // Allouer la structure CSR
    SparseMatrixCSR* csr = (SparseMatrixCSR*)malloc(sizeof(SparseMatrixCSR));
    if (csr == NULL) {
        fprintf(stderr, "Erreur d'allocation mémoire pour la structure CSR\n");
        exit(EXIT_FAILURE);
    }
    
    csr->values = (float*)malloc(nnz * sizeof(float));
    csr->col_indices = (int*)malloc(nnz * sizeof(int));
    csr->row_ptr = row_offsets;
    csr->row = dense->row;
    csr->col = dense->col;
    csr->nnz = nnz;

    // Phase 2: Remplir la structure CSR en parallèle
    pthread_t fill_threads[NUM_THREADS];
    ThreadDataFillCSR fill_data[NUM_THREADS];

    for (int t = 0; t < NUM_THREADS; t++) {
        fill_data[t].dense = dense;
        fill_data[t].csr = csr;
        fill_data[t].row_offsets = row_offsets;
        fill_data[t].thread_id = t;
        pthread_create(&fill_threads[t], NULL, fillCSRThread, &fill_data[t]);
    }

    for (int t = 0; t < NUM_THREADS; t++) {
        pthread_join(fill_threads[t], NULL);
    }

    free(nnz_per_row);
    return csr;
}




// Fonction pour compter les NNZ par colonne
void* countNNZPerColThread(void* arg) {
    ThreadDataCSC_Count* data = (ThreadDataCSC_Count*)arg;
    
    for (int j = data->thread_id; j < data->dense->col; j += NUM_THREADS) {
        data->nnz_per_col[j] = 0;
        for (int i = 0; i < data->dense->row; i++) {
            if (data->dense->matrix[i][j] != 0.0L) {
                data->nnz_per_col[j]++;
            }
        }
    }
    
    pthread_exit(NULL);
}

// Fonction pour remplir la structure CSC
void* fillCSCThread(void* arg) {
    ThreadDataCSC_Fill* data = (ThreadDataCSC_Fill*)arg;
    
    for (int j = data->thread_id; j < data->dense->col; j += NUM_THREADS) {
        int offset = data->col_offsets[j];
        for (int i = 0; i < data->dense->row; i++) {
            if (data->dense->matrix[i][j] != 0.0L) {
                data->csc->values[offset] = data->dense->matrix[i][j];
                data->csc->row_indices[offset] = i;
                offset++;
            }
        }
    }
    
    pthread_exit(NULL);
}

// Fonction parallèle pour convertir une matrice dense en CSC
SparseMatrixCSC* dense_to_csc_parallel(Matrix* dense) {
    // Phase 1: Compter le nombre de non-zéros (NNZ) par colonne
    int* nnz_per_col = (int*)calloc(dense->col, sizeof(int));
    if (nnz_per_col == NULL) {
        fprintf(stderr, "Erreur d'allocation mémoire pour nnz_per_col\n");
        exit(EXIT_FAILURE);
    }

    pthread_t count_threads[NUM_THREADS];
    ThreadDataCSC_Count count_data[NUM_THREADS];

    // Compter les NNZ par colonne en parallèle
    for (int t = 0; t < NUM_THREADS; t++) {
        count_data[t].dense = dense;
        count_data[t].nnz_per_col = nnz_per_col;
        count_data[t].thread_id = t;
        pthread_create(&count_threads[t], NULL, countNNZPerColThread, &count_data[t]);
    }

    for (int t = 0; t < NUM_THREADS; t++) {
        pthread_join(count_threads[t], NULL);
    }

    // Calculer le NNZ total et les offsets de colonne
    int nnz = 0;
    int* col_offsets = (int*)malloc((dense->col + 1) * sizeof(int));
    col_offsets[0] = 0;
    
    for (int j = 0; j < dense->col; j++) {
        nnz += nnz_per_col[j];
        col_offsets[j + 1] = col_offsets[j] + nnz_per_col[j];
    }

    // Allouer la structure CSC
    SparseMatrixCSC* csc = (SparseMatrixCSC*)malloc(sizeof(SparseMatrixCSC));
    if (csc == NULL) {
        fprintf(stderr, "Erreur d'allocation mémoire pour la structure CSC\n");
        exit(EXIT_FAILURE);
    }
    
    csc->values = (float*)malloc(nnz * sizeof(float));
    if (csc->values == NULL) {
        fprintf(stderr, "Erreur d'allocation mémoire pour values\n");
        exit(EXIT_FAILURE);
    }
    
    csc->row_indices = (int*)malloc(nnz * sizeof(int));
    if (csc->row_indices == NULL) {
        fprintf(stderr, "Erreur d'allocation mémoire pour row_indices\n");
        exit(EXIT_FAILURE);
    }
    
    csc->col_ptr = col_offsets;
    csc->row = dense->row;
    csc->col = dense->col;
    csc->nnz = nnz;

    // Phase 2: Remplir la structure CSC en parallèle
    pthread_t fill_threads[NUM_THREADS];
    ThreadDataCSC_Fill fill_data[NUM_THREADS];

    for (int t = 0; t < NUM_THREADS; t++) {
        fill_data[t].dense = dense;
        fill_data[t].csc = csc;
        fill_data[t].col_offsets = col_offsets;
        fill_data[t].thread_id = t;
        pthread_create(&fill_threads[t], NULL, fillCSCThread, &fill_data[t]);
    }

    for (int t = 0; t < NUM_THREADS; t++) {
        pthread_join(fill_threads[t], NULL);
    }

    free(nnz_per_col);
    return csc;
}

// ========== OPTIMISATIONS AVANCÉES ==========

// Fonction pour optimiser l'allocation de matrices avec alignement mémoire
Matrix* createAlignedMatrix(int rows, int cols) {
    Matrix* mat = (Matrix*)malloc(sizeof(Matrix));
    if (mat == NULL) {
        perror("Erreur d'allocation de mémoire pour la matrice");
        exit(EXIT_FAILURE);
    }
    mat->row = rows;
    mat->col = cols;
    
    // Allocation alignée pour optimiser les accès vectoriels
    mat->matrix = (float**)aligned_alloc(64, rows * sizeof(float*));
    if (mat->matrix == NULL) {
        perror("Erreur d'allocation de mémoire alignée pour les lignes");
        free(mat);
        exit(EXIT_FAILURE);
    }

    for (int i = 0; i < rows; i++) {
        // Alignement sur 64 bytes pour optimiser les performances SIMD
        mat->matrix[i] = (float*)aligned_alloc(64, cols * sizeof(float));
        if (mat->matrix[i] == NULL) {
            perror("Erreur d'allocation de mémoire alignée pour les colonnes");
            for (int j = 0; j < i; j++) {
                free(mat->matrix[j]);
            }
            free(mat->matrix);
            free(mat);
            exit(EXIT_FAILURE);
        }
        // Initialisation à zéro
        memset(mat->matrix[i], 0, cols * sizeof(float));
    }
    return mat;
}

// Version optimisée de la multiplication avec préfetching
void* multiplyThreadAdvanced(void* arg) {
    MulThreadData* data = (MulThreadData*)arg;
    
    if (data->start_row >= data->end_row) {
        pthread_exit(NULL);
    }
    
    // Optimisations avancées avec préfetching
    for (int ii = data->start_row; ii < data->end_row; ii += BLOCK_SIZE) {
        for (int kk = 0; kk < data->mat1->col; kk += BLOCK_SIZE) {
            for (int jj = 0; jj < data->result->col; jj += BLOCK_SIZE) {
                int i_max = (ii + BLOCK_SIZE < data->end_row) ? ii + BLOCK_SIZE : data->end_row;
                int j_max = (jj + BLOCK_SIZE < data->result->col) ? jj + BLOCK_SIZE : data->result->col;
                int k_max = (kk + BLOCK_SIZE < data->mat1->col) ? kk + BLOCK_SIZE : data->mat1->col;

                for (int i = ii; i < i_max; i++) {
                    // Préfetching de la ligne suivante
                    if (i + 1 < i_max) {
                        __builtin_prefetch(&data->mat1->matrix[i+1][kk], 0, 3);
                    }
                    
                    for (int k = kk; k < k_max; k++) {
                        float mat1_ik = data->mat1->matrix[i][k];
                        if (mat1_ik == 0.0f) continue;
                        
                        // Préfetching de la ligne suivante de mat2
                        if (k + 1 < k_max) {
                            __builtin_prefetch(&data->mat2->matrix[k+1][jj], 0, 3);
                        }
                        
                        // Vectorisation manuelle optimisée avec déroulage de boucle
                        int j = jj;
                        for (; j + 7 < j_max; j += 8) {
                            float *result_ptr = &data->result->matrix[i][j];
                            float *mat2_ptr = &data->mat2->matrix[k][j];
                            
                            result_ptr[0] += mat1_ik * mat2_ptr[0];
                            result_ptr[1] += mat1_ik * mat2_ptr[1];
                            result_ptr[2] += mat1_ik * mat2_ptr[2];
                            result_ptr[3] += mat1_ik * mat2_ptr[3];
                            result_ptr[4] += mat1_ik * mat2_ptr[4];
                            result_ptr[5] += mat1_ik * mat2_ptr[5];
                            result_ptr[6] += mat1_ik * mat2_ptr[6];
                            result_ptr[7] += mat1_ik * mat2_ptr[7];
                        }
                        for (; j < j_max; j++) {
                            data->result->matrix[i][j] += mat1_ik * data->mat2->matrix[k][j];
                        }
                    }
                }
            }
        }
    }
    
    pthread_exit(NULL);
}

// Version ultra-optimisée de la multiplication parallèle
Matrix* multiplyMatricesParallelAdvanced(Matrix* mat1, Matrix* mat2) {
    if (mat1->col != mat2->row) {
        fprintf(stderr, "Erreur: Les dimensions des matrices ne permettent pas la multiplication.\n");
        exit(EXIT_FAILURE);
    }
    
    if (mat1->row == 0 || mat2->col == 0 || mat1->col == 0) {
        fprintf(stderr, "Erreur: Matrice vide détectée\n");
        exit(EXIT_FAILURE);
    }
    
    // Utiliser l'allocation alignée pour de meilleures performances
    Matrix* result = createAlignedMatrix(mat1->row, mat2->col);
    if (result == NULL || result->matrix == NULL) {
        fprintf(stderr, "Erreur: Échec de création de la matrice résultat\n");
        exit(EXIT_FAILURE);
    }
    
    pthread_t threads[NUM_THREADS];
    MulThreadData thread_data[NUM_THREADS];
    
    // Distribution optimisée du travail
    int rows_per_thread = mat1->row / NUM_THREADS;
    int remaining_rows = mat1->row % NUM_THREADS;
    
    int start_row = 0;
    int active_threads = 0;
    
    for (int i = 0; i < NUM_THREADS && start_row < mat1->row; i++) {
        thread_data[i].mat1 = mat1;
        thread_data[i].mat2 = mat2;
        thread_data[i].result = result;
        thread_data[i].start_row = start_row;
        
        int end_row = start_row + rows_per_thread + (i < remaining_rows ? 1 : 0);
        end_row = (end_row > mat1->row) ? mat1->row : end_row;
        thread_data[i].end_row = end_row;
        
        if (start_row < end_row) {
            // Utiliser la version avancée du thread
            int result_create = pthread_create(&threads[i], NULL, multiplyThreadAdvanced, &thread_data[i]);
            if (result_create != 0) {
                fprintf(stderr, "Erreur: Échec de création du thread %d\n", i);
                exit(EXIT_FAILURE);
            }
            active_threads++;
        }
        
        start_row = end_row;
    }
    
    for (int i = 0; i < active_threads; i++) {
        int result_join = pthread_join(threads[i], NULL);
        if (result_join != 0) {
            fprintf(stderr, "Erreur: Échec d'attente du thread %d\n", i);
        }
    }
    
    return result;
}