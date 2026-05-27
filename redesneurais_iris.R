library(nnet)
library(caret)
library(ggplot2) # <-- Adicionado para plotar a matriz bonita

# [Configuração inicial dos dados - assumindo que train_data e test_data existem]
# set.seed(42)
# split <- caTools::sample.split(iris$Species, SplitRatio = 0.7)
# train_data <- subset(iris, split == TRUE)
# test_data  <- subset(iris, split == FALSE)

# 1. TREINAMENTO DO MODELO (NNET)
set.seed(42) 
nn_model <- nnet(Species ~ ., data = train_data, size = 5, decay = 0.01, trace = FALSE, MaxNWts = 10000)

print(summary(nn_model))

# 2. PREVISÕES
nn_probabilities <- predict(nn_model, newdata = test_data, type = "raw")
nn_predictions <- as.factor(colnames(nn_probabilities)[apply(nn_probabilities, 1, which.max)])

# Garante que as classes estão perfeitamente alinhadas
levels(nn_predictions) <- levels(test_data$Species)

# 3. AVALIAÇÃO MATEMÁTICA
nn_accuracy <- sum(nn_predictions == test_data$Species) / length(nn_predictions)
print(paste("Neural Network Accuracy:", round(nn_accuracy, 4)))

# Padrão de Engenharia: Chame o confusionMatrix passando os vetores predito/real
nn_metrics <- caret::confusionMatrix(nn_predictions, test_data$Species)
print("Neural Network Metrics:")
print(nn_metrics)

# -------------------------------------------------------------------------
# GERANDO A IMAGEM DA MATRIZ DE CONFUSÃO
# -------------------------------------------------------------------------

# OPÇÃO A: Gráfico Profissional usando ggplot2 (Heatmap)
# Convertemos a tabela de confusão em um data frame para o ggplot entender
df_cm <- as.data.frame(nn_metrics$table)

ggplot(data = df_cm, aes(x = Reference, y = Prediction, fill = Freq)) +
  geom_tile(color = "white") +
  scale_fill_gradient(low = "#e0f3f8", high = "#2c7bb6") +
  geom_text(aes(label = Freq), vjust = 1, size = 6, fontface = "bold") +
  theme_minimal() +
  labs(title = "Matriz de Confusão - Rede Neural",
       x = "Valores Reais (Reference)",
       y = "Valores Preditos (Prediction)",
       fill = "Contagem") +
  theme(plot.title = element_text(hjust = 0.5, face = "bold", size = 14),
        axis.text = element_text(size = 11, face = "bold"))

# OPÇÃO B: Gráfico Nativo Rápido (Se quiser apenas testar sem ggplot)
# Descomente a linha abaixo para testar o gráfico clássico de quadrantes:
# fourfoldplot(nn_metrics$table, color = c("#CC6666", "#99CC99"), conf.level = 0, margin = 1, main = "Matriz de Confusão")