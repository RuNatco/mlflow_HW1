# Отчёт по эксперименту в MLflow для homework_mavletova

## Общая информация
Проанализированы 13 запусков. Эксперименты сгруппированы по 4 разрезам:
- `A_`: влияние размера train (`train_size`);
- `B_`: влияние типа модели (`model_type`);
- `C_`: влияние solver для логистической регрессии;
- `D_`: влияние набора признаков (all features vs subset) для best model.


## Разрез A: размер тренировочного датасета (LogReg)

Гипотеза: увеличение `train_size` повышает качество модели.  
Параметр: `train_size`  
Сетка: `1000 -> 6000 -> 15000 -> 20000`  
Фиксировано: `model_type=logreg`, `solver=lbfgs`, `C=1`, одинаковый subset фич.

### Сравнение запусков

| Run | train_size | accuracy | f1_score | pr_auc | precision | recall | roc_auc |
|---|---:|---:|---:|---:|---:|---:|--------:|
| A_train_size_1000 | 1000 | 0.755 | 0.211 | 0.416 | 0.464 | 0.137 |   0.745 |
| A_train_size_6000 | 6000 | 0.752 | 0.125 | 0.418 | 0.407 | 0.074 |   0.748 |
| A_train_size_15000 | 15000 | 0.752 | 0.144 | 0.417 | 0.417 | 0.087 |  0.7488 |
| A_train_size_20000 | 20000 | 0.751 | 0.136 | 0.417 | 0.406 | 0.082 |  0.7487 |

**Вывод:** по `roc_auc` есть минимальный рост (`0.745 -> 0.7488`), логрег упирается в свой предел.


## Разрез B: тип модели

Гипотеза: tree/boosting модели дадут лучшее качество, чем LogReg.  
Параметр: `model_type`  
Сравнение: `logreg`, `decision_tree`, `random_forest`, `gradient_boosting`  
Фиксировано: `train_size=full`, одинаковый subset фич.

### Сравнение запусков

| Run | model_type | accuracy | f1_score | pr_auc | precision | recall | roc_auc |
|---|---|---:|---:|---:|---:|---:|---:|
| B_model_type_logreg | logreg | 0.752 | 0.129 | 0.416 | 0.402 | 0.076 | 0.748 |
| B_model_type_decisiontree | decision_tree | 0.818 | 0.555 | 0.632 | 0.670 | 0.474 | 0.862 |
| B_model_type_randomforest | random_forest | 0.825 | 0.581 | 0.678 | 0.683 | 0.506 | 0.876 |
| B_model_type_gradientboosting | gradient_boosting | 0.828 | 0.582 | 0.687 | 0.696 | 0.501 | 0.880 |

**Вывод:** гипотеза подтверждена. Лучший тип модели на этом этапе — `gradient_boosting`, 
далее `random_forest`; обе сильно лучше `logreg`.


## Разрез C: solver для Logistic Regression

Гипотеза: выбор solver влияет на качество LogReg.  
Параметр: `solver`  
Сетка: `lbfgs`, `liblinear`, `sag`, `saga`  
Фиксировано: `model_type=logreg`, `train_size=15000`, одинаковые фичи, `C=1`, `max_iter=500`.

### Сравнение запусков

| Run | solver | accuracy | f1_score | pr_auc | precision | recall | roc_auc |
|---|---|---:|---:|---:|---:|---:|---:|
| C_logreg_solver_type_lbfgs | lbfgs | 0.752 | 0.144 | 0.417 | 0.417 | 0.087 | 0.749 |
| C_logreg_solver_type_liblinear | liblinear | 0.752 | 0.140 | 0.417 | 0.412 | 0.084 | 0.749 |
| C_logreg_solver_type_sag | sag | 0.751 | 0.139 | 0.417 | 0.407 | 0.084 | 0.749 |
| C_logreg_solver_type_saga | saga | 0.751 | 0.134 | 0.417 | 0.404 | 0.080 | 0.749 |

**Вывод:** влияние solver минимально, все варианты дают почти одинаковый `roc_auc=0.749`.


## Разрез D: набор признаков (для Gradient Boosting)

Гипотеза: использование полного набора признаков улучшает качество по сравнению с subset.  
Параметр: `features`  
Сравнение: subset (7 фич) vs all features (14 фич)  
Фиксировано: `model_type=gradient_boosting`, `n_estimators=300`, `learning_rate=0.05`, `max_depth=3`, `train_size=full`.

### Сравнение запусков

| Run | features | accuracy | f1_score | pr_auc | precision | recall | roc_auc |
|---|---|---:|---:|---:|---:|---:|---:|
| B_model_type_gradientboosting | subset(7) | 0.828 | 0.582 | 0.687 | 0.696 | 0.501 | 0.880 |
| D_gradient_boosting_all_features | all(14) | 0.869 | 0.686 | 0.821 | 0.803 | 0.599 | 0.925 |

**Вывод:** гипотеза подтверждена. Переход к полному набору фич дал сильный прирост по всем метрикам; `roc_auc` вырос с `0.880` до `0.925`.


## Лучший запуск

- Run name: `D_gradient_boosting_all_features`
- Best ROC-AUC: `0.925`

## Итог
Корректно исследованы 4 разреза. Главный фактор улучшения качества — тип модели и особенно расширение набора признаков.