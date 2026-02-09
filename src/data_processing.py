"""
Titanic 项目的数据处理模块。

本模块负责：
1. 读取原始数据集（train / test）
2. 做基础特征工程
3. 构建并执行缺失值处理 + 类别编码流程
4. 输出可直接用于模型训练的特征矩阵
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Tuple

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


# 项目根目录下的数据目录
DEFAULT_DATA_DIR = Path(__file__).resolve().parent.parent / "data"


@dataclass
class PreparedData:
    """统一封装数据处理结果，方便训练阶段直接使用。"""

    X_train: pd.DataFrame
    y_train: pd.Series
    X_test: pd.DataFrame
    preprocessor: ColumnTransformer


def _to_feature_dataframe(matrix, feature_names, index) -> pd.DataFrame:
    """
    把预处理后的矩阵统一转换为 DataFrame。

    说明:
        预处理器可能返回稠密矩阵（ndarray）或稀疏矩阵（scipy sparse）。
        这里统一处理，避免不同 sklearn 配置下行为不一致。
    """
    if hasattr(matrix, "tocoo"):
        return pd.DataFrame.sparse.from_spmatrix(matrix, columns=feature_names, index=index)
    return pd.DataFrame(matrix, columns=feature_names, index=index)


def load_raw_data(data_dir: Path | str = DEFAULT_DATA_DIR) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    读取 Titanic 原始训练集与测试集。

    参数:
        data_dir: 数据目录，内部应包含 train.csv 与 test.csv

    返回:
        (train_df, test_df)
    """
    data_dir = Path(data_dir)
    train_path = data_dir / "train.csv"
    test_path = data_dir / "test.csv"

    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)
    return train_df, test_df


def _normalize_title(title: str) -> str:
    """
    规范化称谓（Title），把低频称谓合并到少量类别中。

    说明:
        Titanic 的 Name 字段中包含称谓信息，称谓与年龄、性别、社会身份相关，
        对生存预测通常是有效特征。
    """
    title_map = {
        "Mlle": "Miss",
        "Ms": "Miss",
        "Mme": "Mrs",
        "Lady": "Rare",
        "Countess": "Rare",
        "Capt": "Rare",
        "Col": "Rare",
        "Don": "Rare",
        "Dr": "Rare",
        "Major": "Rare",
        "Rev": "Rare",
        "Sir": "Rare",
        "Jonkheer": "Rare",
        "Dona": "Rare",
    }
    return title_map.get(title, title)


def _extract_title(name_series: pd.Series) -> pd.Series:
    """
    从 Name 字段提取称谓（Title）。

    Titanic 的姓名一般形如：LastName, Title. FirstName
    """
    titles = name_series.str.extract(r",\s*([^\.]+)\.", expand=False).fillna("Unknown").str.strip()
    return titles.map(_normalize_title)


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    构建模型输入特征。

    这里会创建新特征，并选取用于建模的列。
    """
    out = df.copy()

    # 从姓名中提取称谓特征
    out["Title"] = _extract_title(out["Name"])

    # 家庭规模 = 兄弟姐妹/配偶数 + 父母/子女数 + 自己
    out["FamilySize"] = out["SibSp"] + out["Parch"] + 1

    # 是否独自乘船（单身旅客）
    out["IsAlone"] = (out["FamilySize"] == 1).astype(int)

    # 是否有舱位号（Cabin 缺失较多，但“是否缺失”本身有信息）
    out["CabinKnown"] = out["Cabin"].notna().astype(int)

    # Embarked 在少量样本中缺失，这里先保留，后续在预处理器里统一填充
    # Fare / Age 也交由预处理器做缺失值处理

    # 选取建模列（尽量保留信息，同时避免直接使用高噪声文本字段）
    selected_columns = [
        "PassengerId",
        "Pclass",
        "Sex",
        "Age",
        "SibSp",
        "Parch",
        "Fare",
        "Embarked",
        "Title",
        "FamilySize",
        "IsAlone",
        "CabinKnown",
    ]
    return out[selected_columns]


def build_preprocessor() -> ColumnTransformer:
    """
    构建特征预处理器：
    1. 数值特征：中位数填充
    2. 类别特征：众数填充 + OneHot 编码
    """
    numeric_features = [
        "PassengerId",
        "Pclass",
        "Age",
        "SibSp",
        "Parch",
        "Fare",
        "FamilySize",
        "IsAlone",
        "CabinKnown",
    ]
    categorical_features = ["Sex", "Embarked", "Title"]

    numeric_pipeline = Pipeline(
        steps=[
            # 数值列用中位数更稳健，减少异常值影响
            ("imputer", SimpleImputer(strategy="median")),
        ]
    )

    categorical_pipeline = Pipeline(
        steps=[
            # 类别列先用众数填充，再做 OneHot 编码
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, numeric_features),
            ("cat", categorical_pipeline, categorical_features),
        ]
    )
    return preprocessor


def prepare_datasets(data_dir: Path | str = DEFAULT_DATA_DIR) -> PreparedData:
    """
    对外主入口：读取数据并完成预处理，返回训练/测试可用特征。

    返回:
        PreparedData，其中：
        - X_train: 处理后的训练特征（DataFrame）
        - y_train: 训练标签（Series）
        - X_test: 处理后的测试特征（DataFrame）
        - preprocessor: 已 fit 的预处理器（训练阶段复用）
    """
    train_df, test_df = load_raw_data(data_dir)

    # 训练标签
    y_train = train_df["Survived"].copy()

    # 统一做特征工程
    X_train_raw = build_features(train_df)
    X_test_raw = build_features(test_df)

    # 构建并拟合预处理器（只在训练集上 fit，避免数据泄漏）
    preprocessor = build_preprocessor()
    X_train_processed = preprocessor.fit_transform(X_train_raw)
    X_test_processed = preprocessor.transform(X_test_raw)

    # 获取处理后的特征名，方便后续分析/调试
    feature_names = preprocessor.get_feature_names_out()

    # 转成 DataFrame，便于查看与调试（模型可直接用 numpy/sparse 也可以）
    X_train = _to_feature_dataframe(X_train_processed, feature_names, train_df.index)
    X_test = _to_feature_dataframe(X_test_processed, feature_names, test_df.index)

    return PreparedData(
        X_train=X_train,
        y_train=y_train,
        X_test=X_test,
        preprocessor=preprocessor,
    )


if __name__ == "__main__":
    # 快速自检：执行一次完整数据处理并打印维度
    data = prepare_datasets()
    print(f"X_train shape: {data.X_train.shape}")
    print(f"y_train shape: {data.y_train.shape}")
    print(f"X_test shape: {data.X_test.shape}")
