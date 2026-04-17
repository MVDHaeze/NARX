1. Simulation pilot: à vérifier/refactor mais à priori ok?
2. Pilot Sysident:
   1. parameter selection approach:
      - en gros, ACF pour l'order du model (output) -> get max lag au dessus du seuil de significativité -> AIC d'un range autour de cette valeur -> limite plot pour montrer la convexité et le minimum selectionné
      - pour le delay, CCF input/output (x2) -> get spike puis AIC d'un range autour
      - eventuellement justification de l'aic pour penaliser l'overfitting si on prend lag grand
      - n_a, n_b and d
   2. MIMO:
      - faut que je retrouve les notes pour eviter l'explosion du model
   3. Baseline approach:
      - OLS (semblerait etre courant), polynomial regression également
      - sklearn pour le pipeline
   4. DL Approach:
      - FFNN?