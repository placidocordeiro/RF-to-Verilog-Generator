import joblib
import numpy as np
import os
from dotenv import load_dotenv

# Carrega variáveis do arquivo .env localizado no diretório acima
load_dotenv(os.path.join(os.path.dirname(__file__), '../.env'))

# Lê as constantes do .env, usando os valores default especificados
MODEL_PATH = os.getenv("MODEL_PATH", "../model/rf_iris.joblib")
BIT_WIDTH = int(os.getenv("BIT_WIDTH", 8))
FEATURES = list(map(int, os.getenv("FEATURES", "0,1").split(',')))

data = joblib.load(MODEL_PATH)

# Se o joblib contém dicionário (como no train_rf.py adaptado):
if isinstance(data, dict):
    rf = data["model"]
    BIT_WIDTH = data.get("bit_width", BIT_WIDTH)
    FEATURES = data.get("features", FEATURES)
else:
    rf = data  # caso tenha salvo apenas o modelo

n_classes = rf.n_classes_
n_features = len(FEATURES)

def tree_to_verilog(tree, tree_id):
    """Gera Verilog para uma árvore individual."""
    lines = []
    # cabeçalho do módulo
    feat_ports = ", ".join([f"input [{BIT_WIDTH-1}:0] feat{i}" for i in range(n_features)])
    lines.append(f"module tree{tree_id}({feat_ports}, output reg [{n_classes-1}:0] vote);\n")

    def recurse(node, depth):
        indent = "  " * depth
        left = tree.children_left[node]
        right = tree.children_right[node]

        if left == -1 and right == -1:
            # nó folha → gera atribuição para vote
            vals = tree.value[node][0]
            cls = int(np.argmax(vals))
            bits = ["0"] * n_classes
            bits[cls] = "1"
            bitstr = "".join(bits[::-1])
            lines.append(f"{indent}vote = {n_classes}'b{bitstr};\n")
        else:
            feat = tree.feature[node]
            thr = int(tree.threshold[node])

            # ignorar features fora da lista (para garantir só 2 usadas)
            if feat not in FEATURES:
                # força ir para o ramo mais provável (reduz árvore)
                next_node = right if tree.value[right].sum() > tree.value[left].sum() else left
                recurse(next_node, depth)
                return

            feat_idx = FEATURES.index(feat)
            lines.append(f"{indent}if (feat{feat_idx} > {BIT_WIDTH}'d{thr}) begin\n")
            recurse(right, depth+1)
            lines.append(f"{indent}end else begin\n")
            recurse(left, depth+1)
            lines.append(f"{indent}end\n")

    lines.append("always @(*) begin\n")
    recurse(0, 1)
    lines.append("end\nendmodule\n\n")
    return "".join(lines)

# Define diretório de saída para os arquivos Verilog
verilog_dir = os.path.join(os.path.dirname(__file__), "../verilog_src")
os.makedirs(verilog_dir, exist_ok=True)

# === GERA TODAS AS ÁRVORES ===
with open(os.path.join(verilog_dir, "rf_2feat_trees.v"), "w") as f:
    for i, est in enumerate(rf.estimators_):
        f.write(tree_to_verilog(est.tree_, i))

# === GERA MÓDULO TOP ===
with open(os.path.join(verilog_dir, "rf_top.v"), "w") as f:
    f.write("`timescale 1ns/1ps\n\n")
    ports = ", ".join([f"input [{BIT_WIDTH-1}:0] feat{i}" for i in range(n_features)])
    f.write(f"module rf_top({ports}, output reg [{(n_classes-1).bit_length()-1}:0] class_out);\n")

    # wires para votos
    for i in range(len(rf.estimators_)):
        f.write(f"  wire [{n_classes-1}:0] v{i};\n")
    f.write("\n")

    # instanciar árvores
    for i in range(len(rf.estimators_)):
        feat_conn = ", ".join([f"feat{j}" for j in range(n_features)])
        f.write(f"  tree{i} t{i}({feat_conn}, v{i});\n")
    f.write("\n")

    # contadores por classe
    for c in range(n_classes):
        soma = " + ".join([f"v{i}[{c}]" for i in range(len(rf.estimators_))])
        f.write(f"  wire [7:0] cnt{c} = {soma};\n")
    f.write("\n")

    # lógica para pegar classe de maior contagem
    f.write("  always @(*) begin\n")
    max_expr = "0"
    for c in range(1, n_classes):
        max_expr = f"({max_expr} >= cnt{c} ? {max_expr} : cnt{c})"
    f.write(f"    // encontra maior voto\n")
    f.write(f"    if (cnt0 == {max_expr}) class_out = 0;\n")
    for c in range(1, n_classes):
        f.write(f"    else if (cnt{c} == {max_expr}) class_out = {c};\n")
    f.write("  end\nendmodule\n")
