import pandas as pd
import glob
import os

def run(data,cfg,property_name):
    
    predictions_path = f'properties/{property_name}/predictions'
    all_files = glob.glob(predictions_path + "/*.csv")
    df_list = []    
    for filename in all_files:
        df = pd.read_csv(filename, index_col=None, header=0)
        df_list.append(df)
    prediction_data = pd.concat(df_list, axis=0, ignore_index=True)
    prediction_data['model_net_adt_diff'] = abs(prediction_data['model_net_adt'] - prediction_data['actual_adt'])
    prediction_data['model_gross_adt_diff'] = abs(prediction_data['model_gross_adt'] - prediction_data['actual_adt'])
    prediction_data['property_adt_diff'] = abs(prediction_data['property_adt'] - prediction_data['actual_adt'])

    segments = cfg[0].get('segments', [])

    # Function to assign segments
    def assign_segment(value):
        for min_val, max_val, segment in segments:
            try:
                if min_val <= value < (max_val + 1):
                    return segment
            except Exception as e:
                print(e,value)
        return None  # Handle unexpected values

    # Apply segmentation to the DataFrame
    prediction_data["model_gross_tier"] = prediction_data["model_gross_adt"].apply(assign_segment)
    prediction_data["model_net_tier"] = prediction_data["model_net_adt"].apply(assign_segment)
    prediction_data["property_tier"] = prediction_data["property_adt"].apply(assign_segment)


    prediction_data["adt_tier"] = prediction_data["actual_adt"].apply(assign_segment)
    prediction_data['vs_model_gross'] = prediction_data['model_gross_tier'] - prediction_data['adt_tier'] 
    prediction_data['vs_model_net'] = prediction_data['model_net_tier'] - prediction_data['adt_tier'] 
    prediction_data['vs_property'] = prediction_data['property_tier']  - prediction_data['adt_tier'] 


    prediction_data['model_gross_error'] = prediction_data['model_gross_adt_diff'] ** 2
    prediction_data['model_net_error'] = prediction_data['model_net_adt_diff'] ** 2
    prediction_data['property_error'] = prediction_data['property_adt_diff'] ** 2
    prediction_data['Model gross Vs Property Tiers'] = prediction_data['model_gross_tier'] - prediction_data['property_tier']
    prediction_data['Model net Vs Property Tiers'] = prediction_data['model_net_tier'] - prediction_data['property_tier']

    
    print(f"Unique players: {prediction_data['player_id'].nunique()}")
    print(f"Total combination: {prediction_data.shape[0]}")

    tier_list = [-2,-1,0,1,2]
    vs_model = prediction_data[prediction_data['vs_model_net'].isin(tier_list)].shape[0]/len(prediction_data)
    print(f'VS model Tier covers:{round(vs_model*100,2)}%')
    print(prediction_data[prediction_data['vs_model_net']<=0]['vs_model_net'].value_counts().head(3).to_string())
    print('Over ROI by Model',prediction_data[prediction_data['vs_model_net']<0].shape[0]/len(prediction_data))

    vs_property = prediction_data[prediction_data['vs_property'].isin(tier_list)].shape[0]/len(prediction_data)
    print(f'VS property Tier covers:{round(vs_property*100,2)}%')
    print(prediction_data[prediction_data['vs_property']<=0]['vs_property'].value_counts().head(3).to_string())
    print('Over ROI by property',prediction_data[prediction_data['vs_property']<0].shape[0]/len(prediction_data))
    print('*'*60)    

    output_path = f'properties/{property_name}/output'
    if os.path.exists(output_path) is False:
        os.makedirs(output_path)
    prediction_data.to_csv(f'{output_path}/output.csv',index=False)
