## Guide d'execution de l'algorithme


1 -  Pour executer toutes les versions (sequentielles  et paralleles sur 32 et 64 bits) automatiquement
     executer simplement les commandes : 

     chmod +x run_experiments.sh
     sudo ./run_experiments.sh

    Cela executera automatiquement tous les codes et les resultats seront automatiquement
    sauvegardés en un fichier csv dans le dossier experiments_results

2 - Pour executer un code precis (vous pouvez choisir un main précis)  : 

    + migrer dans le dossier 32 ou 64 bits
    + executer gcc -O3 -o main main_seq_normal.c graph/graph.c matrix/matrix.c layer/layer.c activation/activation.c metrics/metric.c optimizer/optimizer.c  -lm  -lpthread 
      & sudo ./main Data/Data20/X_train.csv Data/Data20/y_train.csv Data/Data20/X_test.csv Data/Data20/y_test.csv

NB :  ignorer les warning
