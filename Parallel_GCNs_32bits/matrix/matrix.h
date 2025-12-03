
#include "../graph/graph.h"


#ifndef MATRIX_H
#define MATRIX_H

typedef struct {
    float** matrix;
    int row;
    int col;
} Matrix;

// Structure de données pour les threads normalisation
typedef struct {
    Matrix* adjMatrix;
    Matrix* degreeMatrix;
    Matrix* normalizedMatrix;
    int thread_id;
} ThreadData;


typedef struct {
    Matrix* mat1;
    Matrix* mat2;
    Matrix* result;
    int start_row;
    int end_row;
} MulThreadData;

typedef struct {
    Matrix* mat1;
    Matrix* mat2;
    Matrix* result;
    int thread_id;
} MuliplyThreadData;

typedef struct {
    Matrix* mat;
    Matrix* bias;
    int thread_id;
} BiaisThreadData;

typedef struct {
    Matrix* mat;
    Matrix* result;
    int thread_id;
} TransposeThreadData;

typedef struct {
    Matrix* mat;
    Matrix* result;
    int thread_id;
} SumColumnThreadData;

typedef struct {
    Graph* graph;
    Matrix* adjMatrix;
    int thread_id;
} ThreadDataAdj;

typedef struct {
    Matrix* adjacency;
    Matrix* result;
    int thread_id;
} ThreadDataAddIdentity;

typedef struct {
    Graph* graph;
    Matrix* features_matrix;
    int thread_id;
} ThreadDataFeatures;

typedef struct {
    Matrix* adjacente;
    Matrix* degreeMatrix;
    int thread_id;
} ThreadDataDegree;



// Structure sparse CSR
typedef struct {
    float* values;
    int* col_indices;
    int* row_ptr;
    int row;
    int col;
    int nnz;
} SparseMatrixCSR;

// Structure pour les données thread
typedef struct {
    Matrix* dense;
    int* nnz_per_row;
    int thread_id;
} ThreadDataCSR;

// Structure pour les données de remplissage
typedef struct {
    Matrix* dense;
    SparseMatrixCSR* csr;
    int* row_offsets;
    int thread_id;
} ThreadDataFillCSR;

// Structure sparse CSC

typedef struct {
    float* values;   // Les valeurs non nulles
    int* row_indices;      // Indices des lignes correspondantes aux valeurs
    int* col_ptr;          // Pointeur vers le début de chaque colonne dans 'values' (taille: n_col + 1)
    int row;               // Nombre de lignes
    int col;               // Nombre de colonnes
    int nnz;               // Nombre total d’éléments non nuls
} SparseMatrixCSC;

// Structures pour les données thread
typedef struct {
    Matrix* dense;
    int* nnz_per_col;
    int thread_id;
} ThreadDataCSC_Count;

typedef struct {
    Matrix* dense;
    SparseMatrixCSC* csc;
    int* col_offsets;
    int thread_id;
} ThreadDataCSC_Fill;

// typedef struct {
//     SparseMatrixCSR* A;
//     Matrix* B;
//     Matrix* result;
//     int start_row;  // Ligne de départ dans la matrice A
//     int end_row;    // Ligne de fin (exclusive) dans la matrice A
// } CSRThreadData;

// Structure pour stocker les informations de bloc
// typedef struct {
//     int start_row;
//     int end_row;
//     int nnz_count;  // Nombre d'éléments non nuls dans ce bloc
// } BlockInfo;

// // Structure de données étendue pour les threads
// typedef struct {
//     SparseMatrixCSR *A;
//     Matrix *B;
//     Matrix *result;
//     int thread_id;
//     BlockInfo block;
// } CSRMultiplyThread;

// Structure pour les données thread avec verrous par ligne
typedef struct {
    SparseMatrixCSR* A;
    Matrix* B;
    Matrix* result;
    int thread_id;
} CSRMultiplyThreadData;

typedef struct {
    SparseMatrixCSC* A;
    Matrix* B;
    Matrix* partial_result;
    int thread_id;
} CSCMultiplyThreadData;


Matrix* createAdjacencyMatrix(Graph* graph);
Matrix* createFeatureMatrix(Graph* graph);
Matrix* createDegreeMatrix(Matrix* adjacente) ;
Matrix* multiplyMatrices( Matrix* mat1,  Matrix* mat2);
Matrix* normalizeAdjacencyMatrix(Matrix* adjMatrix, Matrix* degreeMatrix);
Matrix* add_identity_to_adjacency(Matrix* adjacency);
void freeMatrix(Matrix* mat);
Matrix* createMatrix(int rows, int cols) ;
void writeMatrixToFile(const char* filename, const Matrix work_matrix);
Matrix* load_csv(const char* filename, int rows, int cols);
Matrix* transpose(Matrix* mat);
Matrix* subtract(Matrix* A, Matrix* B);
Matrix* sum_columns(Matrix* mat);
void add_bias(Matrix* mat, Matrix* bias);

// Debut Parrallelisation sans compression de la matrice 
void* normalizeRows(void* arg) ;
Matrix* normalizeAdjacencyMatrix_parallel(Matrix* adjMatrix, Matrix* degreeMatrix);
void* multiplyThread(void* arg);
Matrix* multiplyMatricesParallel(Matrix* mat1, Matrix* mat2);
void* add_bias_thread(void* arg);
void add_bias_parallel(Matrix* mat, Matrix* bias);
void* subtract_thread(void* arg);
Matrix* subtract_parallel(Matrix* A, Matrix* B);
void* transpose_thread(void* arg);
Matrix* transpose_parallel(Matrix* mat) ;
void* sum_columns_thread(void* arg);
Matrix* sum_columns_parallel(Matrix* mat);
// Fin Parrallelisation sans compression de la matrice 


SparseMatrixCSR* dense_to_csr(Matrix* dense);
Matrix* csr_dense_multiply(SparseMatrixCSR* A, Matrix* B);

void* csr_dense_multiply_thread(void* arg);
Matrix* csr_dense_multiply_parallel(SparseMatrixCSR* A, Matrix* B);



// CSC
SparseMatrixCSC* dense_to_csc(Matrix* dense) ;
Matrix* csc_dense_multiply(SparseMatrixCSC* A, Matrix* B) ;

void* csc_dense_multiply_thread(void* arg);
Matrix* csc_dense_multiply_parallel(SparseMatrixCSC* A, Matrix* B);



void apply_dropout(Matrix* mat, float rate);

void* fillAdjacencyMatrix(void* arg);
Matrix* createAdjacencyMatrix_parallel(Graph* graph);

void* addIdentityThread(void* arg) ;
Matrix* add_identity_to_adjacency_parallel(Matrix* adjacency);

void* fillFeaturesThread(void* arg);
Matrix* createFeatureMatrix_parallel(Graph* graph);

void* computeDegreeThread(void* arg);
Matrix* createDegreeMatrix_parallel(Matrix* adjacente);

void* countNNZThread(void* arg);
void* fillCSRThread(void* arg);
SparseMatrixCSR* dense_to_csr_parallel(Matrix* dense);

void* countNNZPerColThread(void* arg);
void* fillCSCThread(void* arg);
SparseMatrixCSC* dense_to_csc_parallel(Matrix* dense);
#endif // MATRIX_H