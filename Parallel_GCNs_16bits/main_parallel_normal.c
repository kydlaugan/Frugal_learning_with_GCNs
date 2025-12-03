#include "graph/graph.h"
#include "layer/layer.h"
#include "metrics/metric.h"
#include "optimizer/optimizer.h"


int main(int argc, char*argv[]) {
        // Measure time
    double start_time = get_time();

     // Detect CPU vendor
    int cpu_vendor = detect_cpu_vendor();
    int cpu_model = 0;

    if (cpu_vendor == VENDOR_INTEL) {
        printf("CPU vendor: Intel\n");
    } else if (cpu_vendor == VENDOR_AMD) {
        printf("CPU vendor: AMD\n");
    } else {
        printf("CPU vendor: Unknown\n");
    }
      // Measure energy consumption before
    double energy_before = 0.0;
    if (cpu_vendor == VENDOR_INTEL) {
        energy_before = get_energy_consumption_intel(&cpu_model);
    } else if (cpu_vendor == VENDOR_AMD) {
        energy_before = get_energy_consumption_amd();
    }

    // Structure pour stocker les métriques de cache globales
    CacheMetrics cache_metrics = {0, 0, 0.0};
    struct perf_event_attr pe_cache_refs, pe_cache_misses;
    long long count_cache_refs, count_cache_misses;
    int fd_cache_refs, fd_cache_misses;

    // Setup cache references counter
    memset(&pe_cache_refs, 0, sizeof(struct perf_event_attr));
    pe_cache_refs.type = PERF_TYPE_HARDWARE;
    pe_cache_refs.size = sizeof(struct perf_event_attr);
    pe_cache_refs.config = PERF_COUNT_HW_CACHE_REFERENCES;
    pe_cache_refs.disabled = 1;
    pe_cache_refs.exclude_kernel = 1;
    pe_cache_refs.exclude_hv = 1;
    
    // Setup cache misses counter
    memset(&pe_cache_misses, 0, sizeof(struct perf_event_attr));
    pe_cache_misses.type = PERF_TYPE_HARDWARE;
    pe_cache_misses.size = sizeof(struct perf_event_attr);
    pe_cache_misses.config = PERF_COUNT_HW_CACHE_MISSES;
    pe_cache_misses.disabled = 1;
    pe_cache_misses.exclude_kernel = 1;
    pe_cache_misses.exclude_hv = 1;
    
    // Open perf events
    fd_cache_refs = perf_event_open(&pe_cache_refs, 0, -1, -1, 0);
    if (fd_cache_refs == -1) {
        fprintf(stderr, "Warning: Cache references measurement unavailable (%s)\n", strerror(errno));
    }
    
    fd_cache_misses = perf_event_open(&pe_cache_misses, 0, -1, -1, 0);
    if (fd_cache_misses == -1) {
        fprintf(stderr, "Warning: Cache misses measurement unavailable (%s)\n", strerror(errno));
        if (fd_cache_refs != -1) {
            close(fd_cache_refs);
        }
    }
    
    // Start counters if available
    if (fd_cache_refs != -1 && fd_cache_misses != -1) {
        ioctl(fd_cache_refs, PERF_EVENT_IOC_RESET, 0);
        ioctl(fd_cache_misses, PERF_EVENT_IOC_RESET, 0);
        ioctl(fd_cache_refs, PERF_EVENT_IOC_ENABLE, 0);
        ioctl(fd_cache_misses, PERF_EVENT_IOC_ENABLE, 0);
    }
    printf("==== Construction du graphe ==== \n");

    // Construction des graphes d'entraînement et de test
    Graph* graph_train = malloc(sizeof(Graph));
    readCSVAndBuildGraph(argv[1], graph_train);


    // Connexion des noeuds
    int num_nodes_train = (graph_train->number_of_nodes[0] << 8) | graph_train->number_of_nodes[1];
    graph_train->edges = malloc(num_nodes_train * num_nodes_train * sizeof(Edge));
    connect_nodes_based_on_similarity_parallel(graph_train, THRESHOLD);
    int num_edges_train = (graph_train->number_of_edges[0] << 24) | (graph_train->number_of_edges[1] << 16) | (graph_train->number_of_edges[2] << 8) | graph_train->number_of_edges[3];
    printf("\nNombre de nœuds Train : %d | Arêtes Train : %d\n", num_nodes_train, num_edges_train);

    // Création des matrices
    //printf("création de la matrice adjacente\n");
    Matrix* adjacencyMatrix = createAdjacencyMatrix_parallel(graph_train);
    adjacencyMatrix = add_identity_to_adjacency_parallel(adjacencyMatrix);
   // printf("création de la matrice de feature\n");
    Matrix* featureMatrix = createFeatureMatrix_parallel(graph_train);
    //printf("création de la matrice degré\n");
    Matrix* degreeMatrix = createDegreeMatrix_parallel(adjacencyMatrix);
   // printf("normalisation de la matrice adjacente\n");
    Matrix* normalizedAdjacencyMatrix = normalizeAdjacencyMatrix_parallel(adjacencyMatrix, degreeMatrix);
    Matrix* Y_total = load_csv(argv[2], num_nodes_train, OUTPUT_DIM);
    
    check_class_distribution(Y_total);


    // Initialisation des couches GCN et des optimisateurs
    GCNLayer* layers[NUM_LAYERS];
    OptimizerState* optimizers[NUM_LAYERS];
    int dims[] = {INPUT_DIM, HIDDEN_DIM, HIDDEN_DIM_2, OUTPUT_DIM};
    char *activations[] = {"relu", "relu", "softmax"};

      for (int i = 0; i < NUM_LAYERS; i++) {
        layers[i] = (GCNLayer*)malloc(sizeof(GCNLayer));
        initialize_layer(layers[i], dims[i], dims[i + 1], activations[i]);
        optimizers[i] = (OptimizerState*)malloc(sizeof(OptimizerState));
        initialize_optimizer(optimizers[i], dims[i], dims[i + 1]);
    }

    printf("\n==== Début de l'apprentissage normale (GCN parallel ) ==== \n");
    for (int epoch = 0; epoch < NUM_EPOCHS; epoch++) {
        // Forward pass
        Matrix* activations_cache[NUM_LAYERS + 1];
        activations_cache[0] = featureMatrix;

        for (int i = 0; i < NUM_LAYERS; i++) {
                activations_cache[i + 1] = multiplyMatricesParallel(normalizedAdjacencyMatrix , activations_cache[i]);
                activations_cache[i + 1] = multiplyMatricesParallel(activations_cache[i + 1], layers[i]->weight);
                add_bias_parallel(activations_cache[i + 1], layers[i]->bias);
                if (strcmp(activations[i], "relu") == 0) {
                    relu_parallel(activations_cache[i + 1]);
                    
                } else {
                    softmax_parallel(activations_cache[i + 1]);
                }
        }

        // Calcul de la perte et de l'accuracy
        float loss = compute_loss_parallel(activations_cache[NUM_LAYERS], Y_total);
        float accuracy = compute_accuracy_parallel(activations_cache[NUM_LAYERS], Y_total);
                        
        // Backpropagation
        Matrix* gradients[NUM_LAYERS];
        gradients[NUM_LAYERS - 1] = subtract_parallel(activations_cache[NUM_LAYERS], Y_total);

        for (int i = NUM_LAYERS - 1; i >= 0; i--) {
            Matrix* trans_prev = transpose_parallel(activations_cache[i]);
            Matrix* temp_1 = multiplyMatricesParallel(normalizedAdjacencyMatrix, gradients[i]);
            Matrix* dW = multiplyMatricesParallel(trans_prev, temp_1);
            Matrix* db = sum_columns_parallel(gradients[i]);

            update_weights_with_optimizer_parallel(layers[i]->weight, dW, optimizers[i], LEARNING_RATE);
            update_weights_with_optimizer_parallel(layers[i]->bias, db, optimizers[i], LEARNING_RATE);

            if (i > 0) {
                Matrix* trans_weight = transpose_parallel(layers[i]->weight);
                Matrix* temp_2 = multiplyMatricesParallel(normalizedAdjacencyMatrix, gradients[i]);
                gradients[i - 1] = multiplyMatricesParallel(temp_2, trans_weight);
                apply_relu_derivative_parallel(gradients[i - 1], activations_cache[i]);
                freeMatrix(trans_weight);
                freeMatrix(temp_2);
            }

            freeMatrix(dW);
            freeMatrix(db);
            freeMatrix(trans_prev);
            freeMatrix(temp_1);
        }

        printf("Epoch %d  | Loss: %.4f |  Accuracy: %.4f\n", epoch + 1,loss , accuracy);
    }
 // Stop cache counters if available
    if (fd_cache_refs != -1 && fd_cache_misses != -1) {
        ioctl(fd_cache_refs, PERF_EVENT_IOC_DISABLE, 0);
        ioctl(fd_cache_misses, PERF_EVENT_IOC_DISABLE, 0);
        
        // Read counter values
        read(fd_cache_refs, &count_cache_refs, sizeof(long long));
        read(fd_cache_misses, &count_cache_misses, sizeof(long long));
        
        // Calculate metrics
        cache_metrics.cache_references = count_cache_refs;
        cache_metrics.cache_misses = count_cache_misses;
        cache_metrics.cache_miss_ratio = (count_cache_refs > 0) ? 
            ((double)count_cache_misses / (double)count_cache_refs) * 100.0 : 0.0;
        
        // Close file descriptors
        close(fd_cache_refs);
        close(fd_cache_misses);
    }
    
    // Measure energy consumption after
    double energy_after = 0.0;
    if (cpu_vendor == VENDOR_INTEL) {
        energy_after = get_energy_consumption_intel(&cpu_model);
    } else if (cpu_vendor == VENDOR_AMD) {
        energy_after = get_energy_consumption_amd();
    }

     // Calculate energy consumption
    double energy_consumed = energy_after - energy_before;

        // Measure execution time
    double end_time = get_time();
    double execution_time = end_time - start_time;

    // Print results
    printf("\nResults:\n");
    printf("Execution time: %.6f seconds\n", execution_time);
    
    // Print cache metrics if available
    if (fd_cache_refs != -1 && fd_cache_misses != -1) {
        printf("Cache references: %lld\n", cache_metrics.cache_references);
        printf("Cache misses: %lld\n", cache_metrics.cache_misses);
        printf("Cache miss ratio: %.2f%%\n", cache_metrics.cache_miss_ratio);
    } else {
        printf("Cache metrics: Not available (requires root privileges)\n");
    }
    
    if (cpu_vendor == VENDOR_INTEL) {
        if (energy_consumed > 0) {
            printf("Energy consumption: %.6f Joules\n", energy_consumed);
        } else {
            printf("Energy consumption: Not available (run with sudo for energy measurements)\n");
            printf("Power efficiency: Not available\n");
        }
    } else if (cpu_vendor == VENDOR_AMD) {
        if (energy_consumed > 0) {
            printf("Energy consumption: %.6f Joules\n", energy_consumed);
        } else {
            printf("Energy consumption: Not available for this AMD CPU\n");
        }
    } else {
        printf("Energy consumption: Not available for this CPU\n");
    }

    // Phase de test
    Graph* graph_test = malloc(sizeof(Graph));
    readCSVAndBuildGraph(argv[3], graph_test);
    int num_nodes_test = (graph_test->number_of_nodes[0] << 8) | graph_test->number_of_nodes[1];
    graph_test->edges = malloc(num_nodes_test * num_nodes_test * sizeof(Edge));
    connect_nodes_based_on_similarity_parallel(graph_test, THRESHOLD);
    int num_edges_test = (graph_test->number_of_edges[0] << 24) | (graph_test->number_of_edges[1] << 16) | (graph_test->number_of_edges[2] << 8) | graph_test->number_of_edges[3];
    printf("Nombre de nœuds Test : %d | Arêtes Test : %d\n", num_nodes_test, num_edges_test);

    Matrix* adjacencyMatrix_test = createAdjacencyMatrix_parallel(graph_test);
    adjacencyMatrix_test = add_identity_to_adjacency_parallel(adjacencyMatrix_test);
    Matrix* featureMatrix_test = createFeatureMatrix_parallel(graph_test);
    Matrix* degreeMatrix_test = createDegreeMatrix_parallel(adjacencyMatrix_test);
    Matrix* normalizedAdjacencyMatrix_test = normalizeAdjacencyMatrix_parallel(adjacencyMatrix_test, degreeMatrix_test);
    Matrix* Y_test = load_csv(argv[4], num_nodes_test, OUTPUT_DIM);

    Matrix* activations_test = predict(featureMatrix_test, adjacencyMatrix_test, layers, activations);

    float accuracy_test = compute_accuracy_parallel(activations_test, Y_test);

    printf("\nTest Accuracy: %.2f %% \n", accuracy_test*100);

    // Libération de mémoire principale
    freeGraph(graph_train);
    freeGraph(graph_test);
    freeMatrix(adjacencyMatrix);
    freeMatrix(featureMatrix);
    freeMatrix(degreeMatrix);
    freeMatrix(normalizedAdjacencyMatrix);
    freeMatrix(Y_total);
    freeMatrix(adjacencyMatrix_test);
    freeMatrix(featureMatrix_test);
    freeMatrix(degreeMatrix_test);
    freeMatrix(normalizedAdjacencyMatrix_test);
    freeMatrix(Y_test);


    for (int i = 0; i < NUM_LAYERS; i++) {
        free_layer(layers[i]);
         free_optimizer(optimizers[i]);
    }
       


    return 0;
}
