### convert the seurat object to h5ad file
library(Seurat)
library(SeuratDisk)

names = c('E3.5','E4.5','E5.25','E5.5','E6.25',
          'E6.5','E6.75','E7.0','E7.25','E7.5',
          'E7.75','E8.0','E8.25','E8.5a','E8.5b',
          'E9.5','E10.5','E11.5','E12.5','E13.5'
          )
         
names = c('S10','S11','S12','S13','S14','S16',
          'S18','S20','S22','S8'
)         
     
names = c('hpf3.3','hpf3.8','hpf4.3','hpf4.8','hpf5.3',
          'hpf6','hpf7','hpf8','hpf9','hpf10',
          'hpf11','hpf12','hpf14','hpf18','hpf24'
)         


for (name in names){
seurat_obj <- readRDS(paste0("SIYU/vio_project/datasets/zebrafish_data/seurat_object_", name, ".rds"))

# Check metadata and factor columns
str(seurat_obj@meta.data)

# Identify factor columns
factor_cols <- sapply(seurat_obj@meta.data, is.factor)
factor_names <- names(seurat_obj@meta.data)[factor_cols]

# Convert factors to characters explicitly to preserve labels
for (col in factor_names) {
  seurat_obj@meta.data[[col]] <- as.character(seurat_obj@meta.data[[col]])
}

# Save as H5Seurat and convert to h5ad again
SaveH5Seurat(seurat_obj, filename = paste0("SIYU/vio_project/datasets/zebrafish_data/seurat_object_", name, ".h5Seurat"), overwrite=TRUE)
Convert(paste0("SIYU/vio_project/datasets/zebrafish_data/seurat_object_", name, ".h5Seurat"), dest = "h5ad", overwrite=TRUE)
}
