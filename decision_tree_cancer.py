# -------------------------------
# Import libraries
# -------------------------------
from sklearn.datasets import load_breast_cancer  # داتا جاهزة لسرطان الثدي
import pandas as pd  # التعامل مع البيانات كـ DataFrame
from sklearn.tree import DecisionTreeClassifier, plot_tree  # بناء ورسم شجرة القرار
from sklearn.model_selection import train_test_split  # تقسيم البيانات تدريب/اختبار
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
import matplotlib.pyplot as plt  # لرسم الشجرة

# -------------------------------
# Load and prepare dataset
# -------------------------------
cancer = load_breast_cancer()  # تحميل البيانات
df = pd.DataFrame(cancer.data, columns=cancer.feature_names)  # تحويل الـ features لـ DataFrame
df['species'] = [cancer.target_names[i] for i in cancer.target]  # إضافة عمود التارجت كأسماء الفئات

df.info()  # معلومات عن الجدول

# -------------------------------
# Split features and target
# -------------------------------
X = df.drop('species', axis=1)  # كل الأعمدة ماعدا التارجت
y = df['species']  # عمود الهدف

# تقسيم البيانات: 80% تدريب، 20% اختبار
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# -------------------------------
# Decision Tree using Entropy
# -------------------------------
model_entropy = DecisionTreeClassifier(
    criterion='entropy',  # استخدام Information Gain
    max_depth=3,          # تحديد عمق الشجرة لتكون بسيطة وسهلة الرسم
    random_state=42
)
model_entropy.fit(X_train, y_train)  # تدريب النموذج

# التنبؤ بالبيانات
y_pred_entropy = model_entropy.predict(X_test)

# تقييم النموذج
accuracy_entropy = accuracy_score(y_test, y_pred_entropy)
print("=" * 50)
print("Decision Tree - Entropy")
print("=" * 50)
print(f"Accuracy: {accuracy_entropy:.4f}")
print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred_entropy))
print("\nClassification Report:")
print(classification_report(y_test, y_pred_entropy))

# رسم شجرة القرار
plt.figure(figsize=(20, 10))
plot_tree(model_entropy, feature_names=cancer.feature_names,
          class_names=cancer.target_names, filled=True, fontsize=10)
plt.title("Decision Tree - Entropy")
plt.show()

# -------------------------------
# Decision Tree using Gini
# -------------------------------
model_gini = DecisionTreeClassifier(
    criterion='gini',  # استخدام Gini Impurity
    max_depth=4,        # عمق صغير للشجرة
    random_state=42
)
model_gini.fit(X_train, y_train)  # تدريب النموذج

# التنبؤ بالبيانات
y_pred_gini = model_gini.predict(X_test)

# تقييم النموذج
accuracy_gini = accuracy_score(y_test, y_pred_gini)
print("=" * 50)
print("Decision Tree - Gini")
print("=" * 50)
print(f"Accuracy: {accuracy_gini:.4f}")
print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred_gini))
print("\nClassification Report:")
print(classification_report(y_test, y_pred_gini))

# رسم شجرة القرار
plt.figure(figsize=(20, 10))
plot_tree(model_gini, feature_names=cancer.feature_names,
          class_names=cancer.target_names, filled=True, fontsize=10)
plt.title("Decision Tree - Gini")
plt.show()

# -------------------------------
# مقارنة النموذجين
# -------------------------------
print("=" * 50)
print("Model Comparison")
print("=" * 50)
print(f"Entropy Accuracy: {accuracy_entropy:.4f}")
print(f"Gini Accuracy:    {accuracy_gini:.4f}")
better = "Entropy" if accuracy_entropy > accuracy_gini else "Gini"
print(f"Best Model: {better}")
