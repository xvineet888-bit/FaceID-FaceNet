from setuptools import setup


setup(
    name="facial-recognition-system-facenet",
    version="2.0.0",
    description="Web-based open-set face identification using FaceNet.",
    packages=["src"],
    python_requires=">=3.10,<3.13",
    install_requires=[
        "numpy==1.26.4",
        "Pillow==10.2.0",
        "opencv-python==4.11.0.86",
        "torch==2.2.2",
        "torchvision==0.17.2",
        "facenet-pytorch==2.6.0",
        "scikit-learn>=1.3",
        "joblib>=1.3",
        "pandas>=2.0",
        "matplotlib>=3.7",
        "seaborn>=0.13",
        "setuptools<81",
        "Flask>=3.0,<4",
        "openpyxl>=3.1",
        "reportlab>=4.0",
    ],
)