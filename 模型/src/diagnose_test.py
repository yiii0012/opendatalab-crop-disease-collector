# -*- coding: utf-8 -*-
import numpy as np
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import f1_score, accuracy_score

z = np.load(r"C:\Users\Administrator\Desktop\data\crop_disease\outputs\ml\features.npz",
            allow_pickle=True)
names = list(z["full_classes"].astype(str))

Xtr, Xva, Xte = z["X_deep_train"], z["X_deep_val"], z["X_deep_test"]
ytr, yva, yte = z["y_full_train"], z["y_full_val"], z["y_full_test"]

print("shapes", Xtr.shape, Xva.shape, Xte.shape)
print("feature L2 norm mean: train=%.2f val=%.2f test=%.2f" % (
    np.linalg.norm(Xtr, axis=1).mean(),
    np.linalg.norm(Xva, axis=1).mean(),
    np.linalg.norm(Xte, axis=1).mean()))
print("feature mean abs: train=%.4f val=%.4f test=%.4f" % (
    np.abs(Xtr).mean(), np.abs(Xva).mean(), np.abs(Xte).mean()))
print("label counts test:", np.bincount(yte, minlength=25).tolist())

sc = StandardScaler().fit(Xtr)
A, B, C = sc.transform(Xtr), sc.transform(Xva), sc.transform(Xte)

for label, mk in [
    ("SVM C10 g0.001", lambda: SVC(C=10, gamma=0.001)),
    ("LR", lambda: LogisticRegression(max_iter=2000)),
    ("RF", lambda: RandomForestClassifier(n_estimators=300, random_state=42, n_jobs=-1)),
]:
    m = mk().fit(A, ytr)
    pv = m.predict(B)
    pt = m.predict(C)
    print(f"{label:16s} val acc={accuracy_score(yva,pv):.3f} f1={f1_score(yva,pv,average='macro'):.3f}"
          f" | test acc={accuracy_score(yte,pt):.3f} f1={f1_score(yte,pt,average='macro'):.3f}")

# train+val
sc2 = StandardScaler().fit(np.vstack([Xtr, Xva]))
Atv = sc2.transform(np.vstack([Xtr, Xva]))
Ct = sc2.transform(Xte)
m = SVC(C=10, gamma=0.001).fit(Atv, np.concatenate([ytr, yva]))
pt = m.predict(Ct)
print("SVM train+val   test acc=%.3f f1=%.3f" % (
    accuracy_score(yte, pt), f1_score(yte, pt, average="macro")))
print("predicted class counts:", np.bincount(pt, minlength=25).tolist())

# 每类 test recall
from sklearn.metrics import classification_report
print(classification_report(yte, pt, target_names=names, digits=3, zero_division=0))
