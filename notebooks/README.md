# Demo Notebooks

[![📂 Download the demo datafiles](https://img.shields.io/badge/📂_Demo_datafiles-Download-0078D4?style=for-the-badge&logo=microsoftonedrive&logoColor=white)](https://instituteicm-my.sharepoint.com/:f:/g/personal/yann_zerlaut_icm-institute_org/IgDwyLQlMrXrQJvlkZUAUKsJAdK8O1S2X_5QEPDffxIIPJs?e=BEcmrR)

Download the folder and store it in `~/DATA/physion_Demo-Datasets`

## Usage 

Notebooks are stored as lightweight python script.
They can be executed using two methods:

1. (*best*) -- Using the [Jupyter extension](https://code.visualstudio.com/docs/datascience/jupyter-notebooks) in the [Visual Studio Code editor](https://code.visualstudio.com/)

2. -- Using the `jupytext` module in `python`. You can get `jupytext` with `pip install jupytext`.
    Then you can transform the scripts to jupyter notebooks with:
    ```
    jupytext --to ipynb *.py
    ```