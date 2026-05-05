## System identification and prediction for MIMO NARX models

### Project Description
This repository contains the deliverable for the 2025-2026 project in INFO-F-422: *Statistical foundations of machine learning*
This project is focus on the identification of discrete-time Multi-Input Multi-Output (MIMO) Nonlinear AutoRegressive
eXogenous (NARX) models.

The objective is to design a machine learning pipeline to learn about the two nonlinear functions used in an unknown MIMO (2x2).
Step includes identification of the lags for both inputs and outputs and the latency/deadtime of the signal, quality of various predictions models and creation of ML pipelines.

### Project Deliverables
Within the root folder, you can find the two expected deliverables for the project:
- **report.ipynb** contains a summary of the various tasks performed throughout the project along with some explanation on decisions taken at various steps. To avoid a particularly long report, additional exploration and test conducted during the project are left in their respective notebooks. If needed, we redirect the reader toward those notebooks in case of more information is needed.
- **submission.npz** is the numpy archive containing our final predictions. 

### Project Architecture
```bash
│   gru_mimo.pth
│   README.md
│   report.ipynb
│   submission.npz
│   __init__.py  
│           
├───data
│       StudentdataNARX.npz
│       
├───mimo
│       config.py
│       gio_simulation_narx.py
│       inference.py
│       measures.py
│       model.py
│       nn.py
│       pilot.py
│       plot.py
│       __init__.py
│           
├───notebooks
│       gru_mimo.pth
│       Pilot 1.ipynb
│       Pilot 2.ipynb
│       pipeline.ipynb
│       submission.npz
│       
├───pytorch
│       pilot1.pth
│       pilot2.pth
│       rapport_best_model.pth
│       
└───references
        INFO_F422_Project_2025_2026.pdf
        Machine Learning in Python for Dynamic Process Systems -- Ankur Kumar, Jesus Flores-Cerrillo.pdf
```

### Group Members

- **[Maxime Vanden Haezevelde](https://github.com/MVDHaeze)** - MA1, Master en statistique *(BA Ingénieur de Gestion 2016)*
- **Giorgio LICCIARDELLO** - MA1, Master en statistique *(BA Ingénieur de Gestion 2025)*
- **Troisième membre** - ?

### References

Kumar, A., & Flores-Cerrillo, J. (2023). *Machine Learning in Python for Dynamic Process Systems: A Practitioner’s Guide for Building Process Modeling, Predictive, and Monitoring Solutions Using Dynamic Data*. MLforPSE. 208 p.