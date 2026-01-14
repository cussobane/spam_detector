import pandas as pd
import numpy as np
import re
import pickle
import os
from typing import Dict, Tuple, List
from datetime import datetime

# ML библиотеки
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import cross_val_score
import warnings
warnings.filterwarnings('ignore')

class MLSpamDetector:
    """
    ML модель для детекции спама с обучением на данных
    """
    
    def __init__(self):
        self.model = None
        self.vectorizer = None
        self.label_encoder = None
        self.model_type = None
        self.is_trained = False
        
        # Пути к файлам
        self.model_path = 'models/spam_model.pkl'
        self.vectorizer_path = 'models/tfidf_vectorizer.pkl'
        self.data_path = 'data/spam_dataset.csv'
        
        # Создаем директории если нет
        os.makedirs('models', exist_ok=True)
        os.makedirs('data', exist_ok=True)
        
        # Попытка загрузить существующую модель
        self.load_model()
    
    def create_synthetic_dataset(self):
        """Создание синтетического датасета для обучения"""
        print("Создание тренировочного датасета...")
        
        # Примеры сообщений спам/не спам
        spam_examples = [
            ("Вы выиграли iPhone 14 Pro! Перейдите по ссылке для получения приза http://prize-win.com", "spam"),
            ("Срочно! Ваша банковская карта заблокирована. Для разблокировки перейдите по ссылке", "spam"),
            ("Кредит до 500000 руб. Одобрение 99%. Без справок о доходах. Звоните!", "spam"),
            ("Работа на дому. Заработок от 80000 в неделю. Начните прямо сейчас", "spam"),
            ("Акция! Скидка 70% на все товары. Только сегодня. Купите сейчас", "spam"),
            ("Инвестируйте в криптовалюту. Гарантия дохода 200% в месяц", "spam"),
            ("Выиграйте автомобиль в нашей лотерее! Участвуйте сейчас", "spam"),
            ("Ваш номер выиграл в лотерее. Для получения выигрыша позвоните", "spam"),
            ("Секретный способ заработка. Доход от 100000 в день", "spam"),
            ("Бесплатный курс по трейдингу. Начните зарабатывать уже сегодня", "spam"),
            ("WINNER!! You've won a $1000 gift card. Call now to claim!", "spam"),
            ("URGENT: Your account has been compromised. Click link to verify", "spam"),
            ("Free entry in 2 a weekly comp to win FA Cup final tkts", "spam"),
            ("Congratulations! You've been selected to win a free iPhone", "spam"),
            ("Your bank account has been suspended. Verify immediately", "spam"),
        ]
        
        ham_examples = [
            ("Привет, как дела? Что нового?", "ham"),
            ("Мама, купи хлеба по дороге домой, пожалуйста", "ham"),
            ("Завтра встреча в 15:00, не забудь подготовить отчет", "ham"),
            ("Спасибо за вчерашнюю помощь, очень выручил", "ham"),
            ("Когда освободишься? Нужно обсудить важный вопрос", "ham"),
            ("Не забудь позвонить бабушке, у нее сегодня день рождения", "ham"),
            ("Что планируешь на выходные? Может сходим в кино?", "ham"),
            ("Передай, пожалуйста, документы Ивану Ивановичу", "ham"),
            ("Забыл дома ключи, можешь открыть дверь?", "ham"),
            ("Увидимся вечером, договорились у метро в 19:00", "ham"),
            ("Hey, how are you doing today?", "ham"),
            ("Can you send me the report by EOD today?", "ham"),
            ("Don't forget to call your mom for her birthday", "ham"),
            ("The meeting has been rescheduled to 3 PM", "ham"),
            ("Thanks for your help with the project yesterday", "ham"),
            ("Are we still meeting for lunch tomorrow?", "ham"),
            ("Could you please review the attached document?", "ham"),
            ("I'll be working from home tomorrow", "ham"),
            ("Let's catch up over coffee sometime this week", "ham"),
            ("Please find the updated schedule attached", "ham"),
        ]
        
        # Создаем расширенный датасет
        all_messages = spam_examples + ham_examples
        expanded_data = []
        
        # Увеличиваем датасет в 10 раз с вариациями
        for _ in range(10):
            for msg, label in all_messages:
                # Создаем небольшие вариации
                variations = [
                    msg,
                    msg.lower(),
                    msg.upper() if label == 'spam' else msg,
                    msg + " Спасибо!" if label == 'ham' else msg + "!!!",
                    "Важно: " + msg if label == 'spam' else msg,
                ]
                
                for var in variations:
                    expanded_data.append({
                        'text': var,
                        'label': label,
                        'language': 'ru' if any(cyr in var.lower() for cyr in 'абвгдеёжзийклмнопрстуфхцчшщъыьэюя') else 'en',
                        'length': len(var),
                        'has_url': int('http' in var.lower() or 'www.' in var.lower()),
                        'has_exclamation': int('!' in var),
                        'has_dollar': int('$' in var or 'usd' in var.lower()),
                        'created_at': datetime.now().isoformat()
                    })
        
        df = pd.DataFrame(expanded_data)
        
        # Сохраняем датасет
        df.to_csv(self.data_path, index=False, encoding='utf-8')
        print(f"Создан датасет: {len(df)} сообщений")
        print(f"Распределение: {df['label'].value_counts().to_dict()}")
        
        return df
    
    def preprocess_text(self, text: str) -> str:
        """Предобработка текста"""
        if not isinstance(text, str):
            return ""
        
        # Приводим к нижнему регистру
        text = text.lower()
        
        # Удаляем URL
        text = re.sub(r'https?://\S+|www\.\S+', '', text)
        
        # Удаляем email адреса
        text = re.sub(r'\S+@\S+', '', text)
        
        # Удаляем специальные символы и цифры
        text = re.sub(r'[^a-zA-Zа-яА-ЯёЁ\s]', ' ', text)
        
        # Удаляем лишние пробелы
        text = re.sub(r'\s+', ' ', text).strip()
        
        return text
    
    def extract_features(self, df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
        """Извлечение признаков из данных"""
        
        # Очищаем текст
        df['cleaned_text'] = df['text'].apply(self.preprocess_text)
        
        # Создаем TF-IDF векторизатор
        self.vectorizer = TfidfVectorizer(
            max_features=1000,        # 1000 самых важных слов
            min_df=2,                 # слово должно встречаться минимум в 2 документах
            max_df=0.95,              # игнорируем слова которые есть в 95% документов
            ngram_range=(1, 2),       # учитываем одиночные слова и пары слов
            stop_words=None           # не используем стоп-слова, так как мультиязычный
        )
        
        # Обучаем векторизатор и преобразуем текст
        X_text = self.vectorizer.fit_transform(df['cleaned_text'])
        
        # Добавляем дополнительные признаки
        X_additional = df[['length', 'has_url', 'has_exclamation', 'has_dollar']].values
        
        # Объединяем признаки
        X = np.hstack([X_text.toarray(), X_additional])
        
        # Кодируем метки
        y = df['label'].map({'spam': 1, 'ham': 0}).values
        
        return X, y
    
    def train_model(self, model_type: str = 'naive_bayes'):
        """Обучение ML модели"""
        print(f"Обучение {model_type} модели...")
        
        # Создаем или загружаем датасет
        if not os.path.exists(self.data_path):
            df = self.create_synthetic_dataset()
        else:
            df = pd.read_csv(self.data_path, encoding='utf-8')
        
        # Извлекаем признаки
        X, y = self.extract_features(df)
        
        # Разделяем на train/test
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        
        print(f"Размер обучающей выборки: {X_train.shape[0]}")
        print(f"Размер тестовой выборки: {X_test.shape[0]}")
        
        # Выбираем модель
        if model_type == 'naive_bayes':
            self.model = MultinomialNB(alpha=0.1)
            self.model_type = 'Naive Bayes'
        elif model_type == 'logistic_regression':
            self.model = LogisticRegression(
                C=1.0,
                max_iter=1000,
                random_state=42,
                class_weight='balanced'
            )
            self.model_type = 'Logistic Regression'
        elif model_type == 'random_forest':
            self.model = RandomForestClassifier(
                n_estimators=100,
                max_depth=10,
                random_state=42,
                class_weight='balanced'
            )
            self.model_type = 'Random Forest'
        else:
            raise ValueError(f"Неизвестный тип модели: {model_type}")
        
        # Обучаем модель
        self.model.fit(X_train, y_train)
        
        # Оцениваем модель
        train_score = self.model.score(X_train, y_train)
        test_score = self.model.score(X_test, y_test)
        
        print(f"\nРезультаты обучения:")
        print(f"Точность на обучающей выборке: {train_score:.2%}")
        print(f"Точность на тестовой выборке: {test_score:.2%}")
        
        # Предсказания на тесте
        y_pred = self.model.predict(X_test)
        
        print("\nОтчет классификации:")
        print(classification_report(y_test, y_pred, target_names=['ham', 'spam']))
        
        # Матрица ошибок
        cm = confusion_matrix(y_test, y_pred)
        print("Матрица ошибок:")
        print(f"True Negative (ham правильно): {cm[0, 0]}")
        print(f"False Positive (ham как spam): {cm[0, 1]}")
        print(f"False Negative (spam как ham): {cm[1, 0]}")
        print(f"True Positive (spam правильно): {cm[1, 1]}")
        
        # Кросс-валидация
        cv_scores = cross_val_score(self.model, X, y, cv=5, scoring='accuracy')
        print(f"\nКросс-валидация (5 folds): {cv_scores.mean():.2%} (+/- {cv_scores.std() * 2:.2%})")
        
        self.is_trained = True
        
        # Сохраняем модель
        self.save_model()
        
        return test_score
    
    def predict(self, text: str, sender: str = None) -> Dict:
        """Предсказание для одного сообщения"""
        if not self.is_trained:
            raise ValueError("Модель не обучена. Сначала вызовите train_model()")
        
        # Предобработка текста
        cleaned_text = self.preprocess_text(text)
        
        # Векторизация текста
        text_vectorized = self.vectorizer.transform([cleaned_text])
        
        # Извлекаем дополнительные признаки
        length = len(text)
        has_url = int('http' in text.lower() or 'www.' in text.lower())
        has_exclamation = int('!' in text)
        has_dollar = int('$' in text or 'usd' in text.lower())
        
        # Создаем массив дополнительных признаков
        additional_features = np.array([[length, has_url, has_exclamation, has_dollar]])
        
        # Объединяем признаки
        X = np.hstack([text_vectorized.toarray(), additional_features])
        
        # Предсказание
        prediction = self.model.predict(X)[0]
        probability = self.model.predict_proba(X)[0]
        
        # Определяем язык
        language = 'ru' if re.search(r'[а-яё]', text.lower()) else 'en'
        
        # Ключевые слова которые могли повлиять
        spam_keywords = self._find_spam_keywords(text)
        
        result = {
            'is_spam': bool(prediction == 1),
            'spam_probability': float(probability[1]),
            'ham_probability': float(probability[0]),
            'confidence': float(abs(probability[1] - 0.5) * 2),  # Уверенность от 0 до 1
            'language': language,
            'model_type': self.model_type,
            'keywords_found': spam_keywords,
            'features': {
                'text_length': length,
                'has_url': bool(has_url),
                'has_exclamation': bool(has_exclamation),
                'has_dollar': bool(has_dollar),
                'cleaned_text': cleaned_text[:200] + '...' if len(cleaned_text) > 200 else cleaned_text
            },
            'timestamp': datetime.now().isoformat()
        }
        
        return result
    
    def _find_spam_keywords(self, text: str) -> List[str]:
        """Находит ключевые слова спама в тексте"""
        spam_keywords = [
            # Русские
            'выиграл', 'выиграли', 'выиграть', 'приз', 'подарок', 'бесплатно',
            'бесплатный', 'срочно', 'срочный', 'кредит', 'деньги', 'гарантия',
            'гарантированно', 'работа на дому', 'заработок', 'инвестиц',
            'акция', 'скидка', 'только сегодня', 'последний шанс',
            
            # Английские
            'win', 'winner', 'won', 'free', 'prize', 'gift', 'card',
            'urgent', 'money', 'cash', 'guarantee', 'guaranteed',
            'congratulations', 'click', 'call now', 'limited time',
            'offer', 'discount', 'investment', 'earn', 'income'
        ]
        
        text_lower = text.lower()
        found_keywords = []
        
        for keyword in spam_keywords:
            if keyword in text_lower:
                found_keywords.append(keyword)
        
        return found_keywords
    
    def save_model(self):
        """Сохранение модели и векторизатора"""
        model_data = {
            'model': self.model,
            'vectorizer': self.vectorizer,
            'model_type': self.model_type,
            'trained_at': datetime.now().isoformat()
        }
        
        with open(self.model_path, 'wb') as f:
            pickle.dump(model_data, f)
        
        print(f"\nМодель сохранена: {self.model_path}")
        print(f"Тип модели: {self.model_type}")
        print(f"Дата обучения: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    
    def load_model(self):
        """Загрузка модели из файла"""
        try:
            if os.path.exists(self.model_path):
                with open(self.model_path, 'rb') as f:
                    model_data = pickle.load(f)
                
                self.model = model_data['model']
                self.vectorizer = model_data['vectorizer']
                self.model_type = model_data['model_type']
                self.is_trained = True
                
                print(f"Загружена модель: {self.model_type}")
                return True
        except Exception as e:
            print(f"Не удалось загрузить модель: {e}")
        
        return False
    
    def evaluate_custom_messages(self, messages: List[Tuple[str, str]]):
        """Оценка модели на пользовательских сообщениях"""
        if not self.is_trained:
            print("Модель не обучена")
            return
        
        results = []
        
        for text, true_label in messages:
            prediction = self.predict(text)
            predicted_label = 'spam' if prediction['is_spam'] else 'ham'
            is_correct = predicted_label == true_label
            
            results.append({
                'text': text[:50] + '...',
                'true_label': true_label,
                'predicted_label': predicted_label,
                'is_correct': is_correct,
                'spam_probability': prediction['spam_probability'],
                'confidence': prediction['confidence']
            })
        
        # Статистика
        correct = sum(1 for r in results if r['is_correct'])
        accuracy = correct / len(results) if results else 0
        
        print(f"\nОценка на {len(results)} сообщениях:")
        print(f"Точность: {accuracy:.2%}")
        print(f"Правильно: {correct} из {len(results)}")
        
        for r in results:
            symbol = '✓' if r['is_correct'] else '✗'
            print(f"{symbol} {r['true_label']}→{r['predicted_label']} ({r['spam_probability']:.1%})")
        
        return results

# Создаем глобальный экземпляр детектора
spam_detector = MLSpamDetector()

def main():
    """Основная функция для тестирования"""
    print("=" * 60)
    print("ML СПАМ-ДЕТЕКТОР")
    print("=" * 60)
    
    # Если модель не загружена, обучаем новую
    if not spam_detector.is_trained:
        print("Обучение новой модели...")
        spam_detector.train_model(model_type='logistic_regression')
    else:
        print(f"Используется загруженная модель: {spam_detector.model_type}")
    
    print("\n" + "=" * 60)
    print("ТЕСТИРОВАНИЕ МОДЕЛИ")
    print("=" * 60)
    
    # Тестовые сообщения
    test_messages = [
        ("Вы выиграли iPhone! Перейдите по ссылке для получения приза", "spam"),
        ("Привет, как дела? Что нового?", "ham"),
        ("WINNER!! You've won a $1000 gift card. Call now!", "spam"),
        ("Hey, are we meeting tomorrow at 3 PM?", "ham"),
        ("СРОЧНО! Кредит до 500000 руб. Гарантия 100%!!!", "spam"),
        ("Мама, купи хлеба по дороге домой, пожалуйста", "ham"),
        ("Free entry to win a luxury car. Click here!", "spam"),
        ("Thanks for your help with the project", "ham"),
    ]
    
    print("\nПредсказания модели:")
    print("-" * 60)
    
    for text, true_label in test_messages:
        result = spam_detector.predict(text)
        
        status = "СПАМ" if result['is_spam'] else "OK"
        correct = (result['is_spam'] and true_label == 'spam') or (not result['is_spam'] and true_label == 'ham')
        symbol = "✓" if correct else "✗"
        
        print(f"\n{symbol} {status} (вероятность: {result['spam_probability']:.1%})")
        print(f"Ожидалось: {true_label}")
        print(f"Язык: {result['language']}")
        print(f"Текст: {text[:60]}...")
        
        if result['keywords_found']:
            print(f"Ключевые слова: {', '.join(result['keywords_found'])}")
    
    print("\n" + "=" * 60)
    print("МОДЕЛЬ ГОТОВА К ИСПОЛЬЗОВАНИЮ")
    print("=" * 60)
    print("\nИспользование:")
    print("1. spam_detector.predict('текст сообщения')")
    print("2. spam_detector.train_model() - переобучение")
    print("3. spam_detector.save_model() - сохранение")

if __name__ == "__main__":
    main()