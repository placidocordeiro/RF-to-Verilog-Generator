# RF-to-Verilog-Generator
## Table of Contents

- [Introduction](#introduction)
- [Usage Tutorial](#usage-tutorial)

## Introduction

This project aims to generate Verilog code from a trained Random Forest for a specific dataset. In the example provided in this repository, the Iris dataset was used and the implementation was configured to run on a Basys3 FPGA. However, the project can be easily adapted for different datasets and hardware platforms as needed by the user.

The code is based on the study presented in the following article:

> "Implementações Eficientes de Random Forest em FPGA de Baixo Custo para Internet das Coisas e Computação de Borda"  
> Alysson Silva, Olavo Silva, Icaro Moreira, José A. Nacif, Ricardo Ferreira

## Usage Tutorial

Follow the steps below to run the project:

1. **Create a Python virtual environment:**
    ```bash
    python -m venv venv
    ```

2. **Activate the virtual environment:**
    - On Windows:
      ```bash
      venv\Scripts\activate
      ```
    - On Linux/Mac:
      ```bash
      source venv/bin/activate
      ```

3. **Install the dependencies:**
    ```bash
    pip install -r requirements.txt
    ```

4. **Train the Random Forest and save the model:**
    ```bash
    python train_rf.py
    ```
    This will generate a `.joblib` file with the trained Random Forest.

5. **Generate the Verilog code from the trained model:**
    ```bash
    python rf_to_verilog.py
    ```

After these steps, the Verilog code will be available for use. It is up to the user to perform synthesis and efficiency comparison as desired. If using the Basys3, you can take advantage of the constraint file provided in the repository when running on Vivado. However, the workflow is fully adaptable for other platforms or methods of using the generated Verilog.
