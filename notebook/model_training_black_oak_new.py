def generate_statistics(df,player_list,group,pred_factor,property_adt,model=None,time_object=None):
    import pandas as pd
    import numpy as np
    from sklearn.metrics import mean_absolute_error

    # !pip install catboost
    
    from catboost import CatBoostRegressor
    from pandas.tseries.offsets import MonthBegin    


    df = df[df['player_id'].isin(player_list)]
    pii_df = df[['player_id','Country1_ID', 'state1', 'city1', 'zip1','BadAddress1', 'gender','EntryDate', 'label\n',]].drop_duplicates()
    pii_df['label'] = pii_df['label\n'].str.strip('\n')
    pii_df['EntryDate'] = pd.to_datetime(pii_df['EntryDate'])
    max_date = df['GamingDate'].max()
    pii_df['lifetime'] = pii_df['EntryDate'].map(lambda x : (max_date-x))
    pii_df['lifetime'] = pii_df['lifetime'].dt.days
    pii_df['state'] = pii_df['state1']
    pii_df['city'] = pii_df['city1']
    pii_df['zip'] = pii_df['zip1']

    pii_df.loc[pii_df['gender'] == 'F', 'gender'] = 0
    pii_df.loc[pii_df['gender'] == 'M', 'gender'] = 1
    pii_df.loc[pii_df['gender'] == 'm', 'gender'] = 1
    pii_df.loc[~pii_df['gender'].isin([0,1]), 'gender'] = 2

    pii_df.loc[pii_df['label'] == 'Classic Tier', 'label'] = 0
    pii_df.loc[pii_df['label'] == 'Emerald Tier', 'label'] = 1
    pii_df.loc[pii_df['label'] == 'Gold Tier', 'label'] = 2
    pii_df.loc[pii_df['label'] == 'Platinum Tier', 'label'] = 3
    pii_df.loc[pii_df['label'] == 'Diamond Tier', 'label'] = 4

    pii_df.drop(columns=['label\n','Country1_ID','BadAddress1','EntryDate','state1', 'city1', 'zip1'],inplace=True)
    pii_df.drop_duplicates('player_id',inplace=True)
    pii_df.fillna(0,inplace=True)

    daily_df = df.groupby(['player_id', 'GamingDate']).agg(
        coin_in=('coin_in', 'sum'),
        coin_out=('coin_out', 'sum'),
        num_sessions=('player_id', 'count'),
        credits_used=('credits_used','sum'),
        points_earned=('points_earned','sum'),
        avg_session_duration=('time_played', 'mean'),
        time_played=('time_played', 'sum'),
        win=('win','sum'),
        jackpot=('jackpot','sum'),
        # miles=('miles','mean'),
        theo_win=('theo_win', 'sum')  # Target variable
        ).reset_index()
    daily_df.sort_values(by=['player_id', 'GamingDate'],inplace=True)
    daily_df = daily_df.reset_index(drop=True)
    # daily_df["theo_win_label"] = daily_df["theo_win"].iloc[1:].tolist() + [None]
    daily_df['theo_win_label'] = daily_df.groupby('player_id')['theo_win'].shift(-1)
    # daily_df.dropna(inplace=True)
    daily_df = pd.merge(left=daily_df,right=pii_df,on='player_id')

    # # Define training and testing periods
    # test_start_date = df['GamingDate'].max() - pd.DateOffset(months=3) + pd.DateOffset(days=-3)
    # test_end_date = test_start_date + pd.DateOffset(days=91)
    # train_start_date = test_start_date - pd.DateOffset(months=36)

    # train_end_date = test_start_date - pd.DateOffset(days=1)

    # Define training and testing periods
    test_start_date = time_object['test_start_date']
    test_end_date = time_object['test_end_date']
    train_start_date = time_object['train_start_date']
    train_end_date = time_object['train_end_date']

    # test_start_date = df['GamingDate'].max() - pd.DateOffset(months=6) + pd.DateOffset(days=-13)
    # test_end_date = test_start_date + pd.DateOffset(days=180)
    # train_start_date = test_start_date - pd.DateOffset(months=36)

    # train_end_date = test_start_date - pd.DateOffset(days=1)

    # print(f"Training period: {train_start_date.date()} to {train_end_date.date()}")
    # print(f"Testing period: {test_start_date.date()} to {test_end_date.date()}")

    # print(f"Training period: {train_start_date.date()} to {train_end_date.date()}")
    # print(f"Testing period: {test_start_date.date()} to {test_end_date.date()}")    

    daily_df['avg_bet'] = daily_df['coin_in'] / daily_df['num_sessions']
    daily_df['avg_bet_time'] = daily_df['coin_in'] / (daily_df['time_played']/60)

    daily_df['reinvestment'] = daily_df['credits_used'] / daily_df['theo_win']
    daily_df['hold'] = daily_df['theo_win'] / daily_df['coin_in']

    daily_df['theo_win_ratio'] = daily_df['theo_win'] / daily_df['win']
    daily_df['min_playdays'] = daily_df['time_played'] / daily_df['num_sessions']

    daily_df['theo_win_time'] = daily_df['theo_win'] / daily_df['time_played'] 

    daily_df['gaming_month_feature'] = daily_df['GamingDate'].dt.to_period('M')  # Format as 'YYYY-MM'
    
    # Compute total theo_win and total plays per month
    monthly_avg_theo = daily_df.groupby(['player_id', 'gaming_month_feature']).agg(
        total_theo_win=('theo_win', 'sum'),  
        total_coin_in=('coin_in','sum'),
        total_win=('win','sum'),
        total_plays=('GamingDate', 'count'),
        total_time_played=('time_played','sum'),
        total_credits_used=('credits_used','sum'),
        coin_in_std=('coin_in','std'),
        theo_win_std=('theo_win','std'),
        max_theo_win=('theo_win','max')
    ).reset_index()

    # Compute average theo_win per play

    monthly_avg_theo['avg_theo_win_per_month'] = monthly_avg_theo['total_theo_win'] / monthly_avg_theo['total_plays']


    monthly_avg_theo['avg_theo_win_to_time_played'] = monthly_avg_theo['total_theo_win'] / monthly_avg_theo['total_time_played']
    monthly_avg_theo['avg_theo_win_to_credits_used'] = monthly_avg_theo['total_theo_win'] / monthly_avg_theo['total_credits_used']

    monthly_avg_theo['max_theo_ratio'] = monthly_avg_theo['max_theo_win'] / monthly_avg_theo['avg_theo_win_per_month']

    monthly_avg_theo['total_theo_win_diff'] = monthly_avg_theo.groupby('player_id')['total_theo_win'].diff()
    monthly_avg_theo['total_coin_in_diff'] = monthly_avg_theo.groupby('player_id')['total_coin_in'].diff()
    monthly_avg_theo['plays_diff'] = monthly_avg_theo.groupby('player_id')['total_plays'].diff()

    monthly_avg_theo['month_start_date'] = monthly_avg_theo['gaming_month_feature']
    monthly_avg_theo['days_in_month'] = monthly_avg_theo['month_start_date'].dt.days_in_month
    monthly_avg_theo['plays_per_day'] = monthly_avg_theo['total_plays'] / monthly_avg_theo['days_in_month']

    # SAFE SHIFTING
    cols_to_shift = [
        "total_theo_win", "total_coin_in","total_win", "total_plays", 
        
        'total_time_played','avg_theo_win_to_time_played',
        'avg_theo_win_to_credits_used','total_credits_used',
        
        "max_theo_win", "avg_theo_win_per_month", "max_theo_ratio", 
        "coin_in_std", "theo_win_std", "total_theo_win_diff", 
        "total_coin_in_diff", "plays_diff","plays_per_day"
    ]

    for col in cols_to_shift:
        monthly_avg_theo[col] = monthly_avg_theo.groupby('player_id')[col].shift(1)

    monthly_avg_theo['theo_win_bin'] = pd.qcut(monthly_avg_theo['avg_theo_win_per_month'], q=3, labels=False).astype(str)

    daily_df = daily_df.merge(right=monthly_avg_theo.drop(columns=['month_start_date', 'days_in_month']), 
                            on=['player_id','gaming_month_feature'],
                            how='left')

    # # Fill missing values
    daily_df.replace([np.inf, -np.inf], np.nan, inplace=True)
    daily_df.fillna(0, inplace=True)
    
    daily_df['is_jackpot_day'] = (daily_df['jackpot'] > 0).astype(int)

    daily_df['bad_row'] = ((daily_df['coin_in'] == 0) | (daily_df['coin_out'] == 0)).astype(int)    

    target = 'theo_win_label'
    _ = list(daily_df.columns)
    features = [i for i in _ if i not in ['player_id',
                                        'theo_win_label',
                                        'gaming_month_feature',
                                        'GamingDate',
                                        ]]
    
    feature_dict = {0:['coin_in','coin_out','num_sessions','credits_used','points_earned','avg_session_duration','time_played','win','theo_win',
                       'avg_bet','avg_bet_time','reinvestment','hold','theo_win_ratio','min_playdays',
                       'gender','label','lifetime','state','city','zip',
                    #    'miles','theo_win_time'
                       ]
               }
    
    if group == 0:
        features = feature_dict[group]    

    train_df = daily_df[(daily_df['GamingDate'] >= train_start_date) & (daily_df['GamingDate'] <= train_end_date)]
    test_df = daily_df[(daily_df['GamingDate'] >= test_start_date) & (daily_df['GamingDate'] <= test_end_date)]
    
    # test_df = test_df[test_df['player_id'].isin(train_df['player_id'])]


    # X_train = train_df[features]
    # y_train = train_df[target]

    X_train = train_df[(train_df['bad_row']==0)][features]
    y_train = train_df[(train_df['bad_row']==0)][target]

    X_test = test_df[features]
    y_test = test_df[target]

    # print("Training data shape:", X_train.shape)

    cat_features = ['label','city','state','gender','zip']
    if group !=0:
        cat_features.extend(['theo_win_bin'])

    if not model:
        model = CatBoostRegressor(iterations=500, 
                                learning_rate= 0.01,
                                loss_function='RMSE',
                                cat_features=cat_features,
                                silent=True)  

        model.fit(X_train, y_train)

    importance = pd.DataFrame(sorted(list(zip(model.feature_names_,model.feature_importances_))))
    importance.columns = ['feature','weight']
    importance.sort_values('weight',ascending=False,inplace=True)
    print('*'*30,'GROUP ',group,'*'*30)
    # print(importance)

    # Make predictions
    y_pred = model.predict(X_test)

    # Evaluate model using MAE
    mae = mean_absolute_error(y_test, y_pred)
    print(f"Mean Absolute Error: {mae:.2f}")

    # Rolling daily prediction & updating dataset
    # print("Performing rolling predictions...")
    predictions = []

    dates = sorted(test_df['GamingDate'].unique())
    for date in dates:
        # print(f"Predicting for date: {date}")
        test_day_df = test_df[test_df['GamingDate'] == date].copy()
        X_test = test_day_df[features]
        y_test = test_day_df[target]

        y_pred = model.predict(X_test)
        
        # Store predictions
        for pid, actual, pred in zip(test_day_df['player_id'], y_test, y_pred):
            pred = pred * pred_factor
            predictions.append({'player_id': pid,
                                'GamingDate': date, 
                                'actual_theo_win': actual,
                                'predicted_theo_win': pred,
                                'diff':actual-pred})


    predictions_df = pd.DataFrame(predictions)
    
    predictions_df['gaming_month'] = predictions_df['GamingDate'].to_numpy().astype('datetime64[M]')
    predictions_df.sort_values(by=['GamingDate'],inplace=True)
    # print('Predictions Completed')

    actual_adt = test_df.copy()
    # actual_adt['gaming_month'] = actual_adt['GamingDate'] - MonthBegin(1)
    actual_adt['gaming_month'] = actual_adt['GamingDate'].to_numpy().astype('datetime64[M]')
    actual_adt = actual_adt.groupby(['player_id', 'gaming_month']).agg(
        days_played=('GamingDate', 'nunique'),
        total_theo=('theo_win', 'sum'),
        total_credits_used=('credits_used', 'sum'),
        # miles=('miles','mean')
    ).reset_index()
    actual_adt['actual_adt'] = (actual_adt['total_theo'] - actual_adt['total_credits_used']) / actual_adt['days_played']
    actual_adt = actual_adt[['player_id','gaming_month','actual_adt']]

    test_players = actual_adt[['player_id', 'gaming_month']].drop_duplicates()
    
    # Calculate Model's ADT
    # print("Calculating Model's ADT...")
    model_adt = predictions_df.groupby(['player_id', 'gaming_month']).first().reset_index()[['player_id',
                                                                                    'gaming_month','GamingDate','predicted_theo_win']]

    model_adt.rename(columns={'predicted_theo_win':'model_gross_adt'},inplace=True)

    adt_summary = model_adt.merge(property_adt, on=['player_id','gaming_month']).merge(actual_adt, on=['player_id','gaming_month'])
    adt_summary.drop(columns=['property_adt_6m','property_adt_12m','property_adt_18m'],inplace=True)
    adt_summary['model_net_adt'] = adt_summary['model_gross_adt'] - adt_summary['avg_credits_used']

    # print("ADT Summary DataFrame created successfully!")
    adt_summary.sort_values(by=['gaming_month','player_id'],inplace=True)
    # print(adt_summary.head())

    adt_summary['model_net_adt_diff'] = abs(adt_summary['model_net_adt'] - adt_summary['actual_adt'])
    adt_summary['model_gross_adt_diff'] = abs(adt_summary['model_gross_adt'] - adt_summary['actual_adt'])
    adt_summary['property_adt_diff'] = abs(adt_summary['property_adt'] - adt_summary['actual_adt'])

    segments = [
        (2500, 9999999, 1),
        (2000, 2499, 2),
        (1500, 1999, 3),
        (1000, 1499, 4),
        (750, 999, 5),
        (500, 749, 6),
        (400, 499, 7),
        (300, 399, 8),
        (250, 299, 9),
        (200, 249, 10),
        (150, 199, 11),
        (100, 149, 12),
        (75, 99, 13),
        (50, 74, 14),
        (30, 49, 15),
        (15, 29, 16),
        (0, 14, 17),
    ]


    # Function to assign segments
    def assign_segment(value):
        if value<0:
            return 17
        for min_val, max_val, segment in segments:
            try:
                if min_val <= value < (max_val + 1):
                # if min_val <= value:
                    return segment
            except Exception as e:
                # print(e,value)
                pass
        return None  # Handle unexpected values

    # Apply segmentation to the DataFrame
    adt_summary["model_gross_tier"] = adt_summary["model_gross_adt"].apply(assign_segment)
    adt_summary["model_net_tier"] = adt_summary["model_net_adt"].apply(assign_segment)
    adt_summary["property_tier"] = adt_summary["property_adt"].apply(assign_segment)


    adt_summary["adt_tier"] = adt_summary["actual_adt"].apply(assign_segment)
    adt_summary['vs_model_gross'] = adt_summary['model_gross_tier'] - adt_summary['adt_tier'] 
    adt_summary['vs_model_net'] = adt_summary['model_net_tier'] - adt_summary['adt_tier'] 
    adt_summary['vs_property'] = adt_summary['property_tier']  - adt_summary['adt_tier'] 


    adt_summary['model_gross_error'] = adt_summary['model_gross_adt_diff'] ** 2
    adt_summary['model_net_error'] = adt_summary['model_net_adt_diff'] ** 2
    adt_summary['property_error'] = adt_summary['property_adt_diff'] ** 2
    adt_summary['Model gross Vs Property Tiers'] = adt_summary['model_gross_tier'] - adt_summary['property_tier']
    adt_summary['Model net Vs Property Tiers'] = adt_summary['model_net_tier'] - adt_summary['property_tier']

    # adt_summary.dropna(subset=['model_gross_tier','model_net_tier','property_tier',
    #                             'adt_tier','vs_model_gross','vs_model_net','vs_property','model_gross_error',
    #                             'model_net_error','property_error','Model gross Vs Property Tiers','Model net Vs Property Tiers'],
    #                 inplace=True)
    
    print(f"Unique players: {adt_summary['player_id'].nunique()}")
    print(f"Total combination: {adt_summary.shape[0]}")

    tier_list = [-2,-1,0,1,2]
    vs_model = adt_summary[adt_summary['vs_model_net'].isin(tier_list)].shape[0]/len(adt_summary)
    print(f'VS model Tier covers:{round(vs_model*100,2)}%')
    print(adt_summary[adt_summary['vs_model_net']<=0]['vs_model_net'].value_counts().head(3).to_string())
    print('Over ROI by Model',adt_summary[adt_summary['vs_model_net']<0].shape[0]/len(adt_summary))

    vs_property = adt_summary[adt_summary['vs_property'].isin(tier_list)].shape[0]/len(adt_summary)
    print(f'VS property Tier covers:{round(vs_property*100,2)}%')
    print(adt_summary[adt_summary['vs_property']<=0]['vs_property'].value_counts().head(3).to_string())
    print('Over ROI by property',adt_summary[adt_summary['vs_property']<0].shape[0]/len(adt_summary))
    print('*'*60)
    # adt_summary.to_csv(f'adt_summary_{group}.csv',index=False)

    adt_summary['group'] = group
    adt_summary['pred_factor'] = pred_factor
    adt_summary['mae'] = mae

    info = {}
    info['model'] = model
    info['mae'] = mae
    info['feature'] = features
    info['group'] = group
    info['pred_factor'] = pred_factor
    info['zero_tier_player'] = adt_summary[adt_summary['vs_model_net']==0].shape[0]

    return {"adt_summary":adt_summary,"info":info,"model":model},predictions_df
    