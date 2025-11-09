import pandas as pd
import json
from sklearn.metrics import mean_absolute_error
from catboost import CatBoostRegressor
import concurrent.futures
import os

def training_group(data, property_name,**kwargs):
    
    property_adt_path = kwargs.get('property_adt_path')
    train_path = kwargs.get('train_path')
    test_path = kwargs.get('test_path')
    player_list = kwargs.get('player_list', {})
    
    group = kwargs.get('group')  
    
    group_info = kwargs.get('group_info')
    
    model = group_info[group].get('model', None)
    pred_factor = group_info[group].get('pred_factor', 1)

    player_list = player_list.get(group)

    train_df = pd.read_csv(f"properties/{property_name}/{train_path}")
    test_df = pd.read_csv(f"properties/{property_name}/{test_path}")

    train_df = train_df[train_df['player_id'].isin(player_list)]
    test_df = test_df[test_df['player_id'].isin(player_list)]

    property_adt = pd.read_csv(f"properties/{property_name}/{property_adt_path}")
    property_adt['gaming_month'] = property_adt['gaming_month'].to_numpy().astype('datetime64[M]')
    
    
    target = 'theo_win_label'
    _ = list(train_df.columns)
    numerical_cols = kwargs.get('numerical_cols', [])
    categorical_cols = kwargs.get('categorical_cols', [])
    
    if group !=0:
        categorical_cols.extend(['theo_win_bin'])

    train_df[categorical_cols] = train_df[categorical_cols].fillna('Unknown')
    test_df[categorical_cols] = test_df[categorical_cols].fillna('Unknown')

    features = numerical_cols + categorical_cols
    
    feature_dict = {0:['coin_in','coin_out','num_sessions','credits_used','points_earned','avg_session_duration',
                       'time_played','win','theo_win','avg_bet','avg_bet_time','reinvestment','hold','theo_win_ratio',
                       'min_playdays',
                       'gender','label','state','city','zip',
                       ]
               }
    
    if group == 0:
        features = feature_dict[group]    

    X_train = train_df[(train_df['bad_row']==0)][features]
    y_train = train_df[(train_df['bad_row']==0)][target]

    X_test = test_df[features]
    y_test = test_df[target]

    if not model:
        
        iterations = kwargs.get('iterations')
        learning_rate = kwargs.get('learning_rate')
        loss_function = kwargs.get('loss_function', 'RMSE')
        model = CatBoostRegressor(iterations=iterations, 
                                learning_rate= learning_rate,
                                loss_function=loss_function,
                                cat_features=categorical_cols,
                                silent=True)  
        model.fit(X_train, y_train)
        model_path = f'properties/{property_name}/model'
        if os.path.exists(model_path) is False:
            os.makedirs(model_path)
        model.save_model(f'{model_path}/group_{group}.cbm')
    
    importance = pd.DataFrame(sorted(list(zip(model.feature_names_,model.feature_importances_))))
    importance.columns = ['feature','weight']
    importance.sort_values('weight',ascending=False,inplace=True)
    print('*'*30,'GROUP ',group,'*'*30)
    importance.to_csv(f'{model_path}/feature_importance_group_{group}.csv',index=False)
    # print(importance)

    # Make predictions
    y_pred = model.predict(X_test)

    # Evaluate model using MAE
    mae = mean_absolute_error(y_test, y_pred)
    print(f"Mean Absolute Error for group {group}: {mae:.2f}")

    # Rolling daily prediction & updating dataset
    # print("Performing rolling predictions...")
    predictions = []

    dates = sorted(test_df['gamingdate'].unique())
    for date in dates:
        # print(f"Predicting for date: {date}")
        test_day_df = test_df[test_df['gamingdate'] == date].copy()
        X_test = test_day_df[features]
        y_test = test_day_df[target]

        y_pred = model.predict(X_test)
        
        # Store predictions
        for pid, actual, pred in zip(test_day_df['player_id'], y_test, y_pred):
            pred = pred * pred_factor
            predictions.append({'player_id': pid,
                                'gamingdate': date, 
                                'actual_theo_win': actual,
                                'predicted_theo_win': pred,
                                'diff':actual-pred})


    predictions_df = pd.DataFrame(predictions)
    
    predictions_df['gaming_month'] = predictions_df['gamingdate'].to_numpy().astype('datetime64[M]')
    predictions_df.sort_values(by=['gamingdate'],inplace=True)
    # print('Predictions Completed')

    actual_adt = test_df.copy()
    actual_adt['gaming_month'] = actual_adt['gamingdate'].to_numpy().astype('datetime64[M]')
    actual_adt = actual_adt.groupby(['player_id', 'gaming_month']).agg(
        days_played=('gamingdate', 'nunique'),
        total_theo=('theo_win', 'sum'),
        total_credits_used=('credits_used', 'sum'),
        # miles=('miles','mean')
    ).reset_index()
    actual_adt['actual_adt'] = (actual_adt['total_theo'] - actual_adt['total_credits_used']) / actual_adt['days_played']
    actual_adt = actual_adt[['player_id','gaming_month','actual_adt']]

    # Calculate Model's ADT
    # print("Calculating Model's ADT...")
    model_adt = predictions_df.groupby(['player_id', 'gaming_month']).first().reset_index()[['player_id',
                                                                                    'gaming_month','gamingdate','predicted_theo_win']]
    

    model_adt.rename(columns={'predicted_theo_win':'model_gross_adt'},inplace=True)

    adt_summary = model_adt.merge(property_adt, on=['player_id','gaming_month']).merge(actual_adt, on=['player_id','gaming_month'])
    adt_summary['model_net_adt'] = adt_summary['model_gross_adt'] - adt_summary['avg_credits_used']

    # print("ADT Summary DataFrame created successfully!")
    adt_summary.sort_values(by=['gaming_month','player_id'],inplace=True)

    adt_summary['group'] = group
    adt_summary['pred_factor'] = pred_factor
    adt_summary['mae'] = mae

    predictions_path = f'properties/{property_name}/predictions'
    if os.path.exists(predictions_path) is False:
        os.makedirs(predictions_path)
    adt_summary.to_csv(f'{predictions_path}/predictions_{group}.csv',index=False)

def run_parallel_training(data, property_name, **kwargs):
        player_list = kwargs.get('player_list', {})
        results = []
        with concurrent.futures.ProcessPoolExecutor() as executor:
            futures = []
            for player_key in player_list.keys():
                params = {
                    "group": player_key,
                }
                params.update(kwargs)
                futures.append(
                    executor.submit(
                        training_group, data, property_name, **params
                    )
                )
            for future in concurrent.futures.as_completed(futures):
                try:
                    results.append(future.result())
                except Exception as e:
                    print(f"Error in thread: {e}")
        return results
    
# --- registry of available feature functions ---
TRAINING_FUNCTIONS = {
    "training_group": training_group,
    "run_parallel_training": run_parallel_training,
}

def run(data,cfg,property_name) -> pd.DataFrame:
    
    player_list_path = cfg[0]['params'].get("player_list_path")
    with open(f"properties/{property_name}/{player_list_path}") as f:
        player_list = json.load(f)
    player_list = {int(k): v for k, v in player_list.items()}
    
    for step in cfg:
        func_name = step["func"]
        params = step.get("params", {})
        params['player_list'] = player_list
        
        if func_name not in TRAINING_FUNCTIONS:
            raise ValueError(f"Unknown feature function: {func_name}")

        func = TRAINING_FUNCTIONS[func_name]
        data = func(data, property_name,**params)

    return data
