import pandas as pd
import json
import ast

def parse_address(address_field):
    if address_field is None:
        return None
    if isinstance(address_field, float) and pd.isna(address_field):
        return None
        
    if isinstance(address_field, dict):
        addr_dict = address_field
    elif isinstance(address_field, str):
        try:
            addr_dict = json.loads(address_field.replace("'", '"'))
        except:
            try:
                addr_dict = ast.literal_eval(address_field)
            except:
                return None
    else:
        return None
    return addr_dict.get('country_code') or addr_dict.get('country_name')

def parse_naics(naics_field):
    # Verificăm dacă e listă INAINTE de pd.isna pentru a evita eroarea de Ambiguous Truth Value
    if isinstance(naics_field, list):
        return [parse_naics(item) for item in naics_field if item is not None]
    
    if naics_field is None:
        return None
    if isinstance(naics_field, float) and pd.isna(naics_field):
        return None
        
    if isinstance(naics_field, dict):
        return naics_field
    if isinstance(naics_field, str):
        try:
            return json.loads(naics_field.replace("'", '"'))
        except:
            try:
                return ast.literal_eval(naics_field)
            except:
                return None
    return None

def deduplicate_companies(df):
    df['_dup_key'] = df['website'].fillna('') + '_' + df['country'].fillna('') + '_' + df['operational_name'].fillna('')
    def choose_best(group):
        non_null_count = group.notna().sum(axis=1)
        return group.loc[non_null_count.idxmax()]
    df_dedup = df.groupby('_dup_key').apply(choose_best, include_groups=False).reset_index(drop=True)
    return df_dedup

def combine_text(row):
    parts = []
    
    def is_present(val):
        if val is None:
            return False
        if isinstance(val, float) and pd.isna(val):
            return False
        return True

    if is_present(row.get('description')):
        parts.append(str(row['description']))
    
    if is_present(row.get('core_offerings')):
        if isinstance(row['core_offerings'], list):
            parts.append(' '.join(row['core_offerings']))
        else:
            parts.append(str(row['core_offerings']))
    
    if is_present(row.get('target_markets')):
        if isinstance(row['target_markets'], list):
            parts.append(' '.join(row['target_markets']))
        else:
            parts.append(str(row['target_markets']))
    
    if is_present(row.get('operational_name')):
        parts.append(str(row['operational_name']))
    
    return ' '.join(parts)
