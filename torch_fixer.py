from torch_geometric.data import Data
import torch

raw = torch.load("cartfeat_MC_presel.pt", map_location='cpu')  # list of tensors
data_list = []

for feats in raw:
    data = Data(x=feats)   # you can also add edge_index etc. here if needed
    data_list.append(data)

torch.save(data_list, "cartfeat.pt")

