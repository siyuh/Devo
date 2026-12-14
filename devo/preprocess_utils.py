import pandas as pd
import mygene
import scanpy as sc
import numpy as np

mg = mygene.MyGeneInfo()

def ensembl_to_gene_symbol(adata_file, species_name):
    adata = sc.read_h5ad(adata_file)
    ensembl_ids = adata.var_names.values
    
    results = mg.querymany(ensembl_ids, 
                           scopes='ensembl.gene', 
                           fields='symbol', 
                           species=species_name,
                           as_dataframe=True)

    ensembl_to_symbol = results['symbol'].fillna('NA').to_dict()
    return ensembl_to_symbol


def map_species_to_human(file_path, species_genes, species_name):
    """
    Map gene symbols from a specified species to human gene symbols.

    Parameters:
        file_path (str): Path to HOM_AllOrganism.rpt file.
        species_genes (list): List of gene symbols from the species.
        species_name (str): Common organism name as in the HOM file 
                            ('mouse, laboratory', 'zebrafish', 'Xenopus').

    Returns:
        pandas.DataFrame: DataFrame with species original gene and corresponding human gene.
    """
    import pandas as pd

    # Load data
    data = pd.read_csv(file_path, sep="\t", header=0)
    data['Symbol_upper'] = data['Symbol'].str.upper()

    # Prepare mapping (case-insensitive)
    #species_map = {gene.upper(): gene for gene in species_genes}

    species_map = {str(gene).upper(): str(gene) for gene in species_genes}

    # Group data by ortholog group
    grouped = data.groupby('DB Class Key')

    mappings = []

    for key, group in grouped:
        human_row = group[group['Common Organism Name'] == 'human']
        species_rows = group[group['Common Organism Name'].str.contains(species_name, case=False)]

        if not human_row.empty and not species_rows.empty:
            human_symbol = human_row['Symbol'].values[0]

            for _, row in species_rows.iterrows():
                species_symbol_upper = row['Symbol_upper']
                if species_symbol_upper in species_map:
                    mappings.append({
                        'Species Gene': species_map[species_symbol_upper],
                        'Human Gene': human_symbol
                    })

    return pd.DataFrame(mappings)


def merge_duplicate_genes(adata):
    """
    Merge duplicate gene names by averaging their expression values.
    
    Parameters:
        adata: AnnData object
        new_var_names: list-like, new gene names (may contain duplicates)
        
    Returns:
        AnnData with unique gene names, duplicates merged by mean.
    """
    adata = adata.copy()
    # Identify duplicate genes
    
    df_expr = adata.to_df()
    df_expr_merged = df_expr.groupby(df_expr.columns, axis=1).mean()

    # Reconstruct AnnData with merged genes
    adata_merged = sc.AnnData(X=df_expr_merged.values, obs=adata.obs.copy(), var=pd.DataFrame(index=df_expr_merged.columns))
    
    return adata_merged


from openai import OpenAI

_client = None


def _openai_client():
    """The client is created on first use; the key is read from the environment variable OPENAI_API_KEY."""
    global _client
    if _client is None:
        _client = OpenAI()
    return _client


def get_embeddings(cell_types, model="text-embedding-3-small"):
   
    response = _openai_client().embeddings.create(
        input=cell_types,
        model=model 
    )

    embeddings = [item.embedding for item in response.data]
    return embeddings