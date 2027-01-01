from sqlalchemy import Integer,Float,String
from sqlalchemy.orm import Mapped,mapped_column

from database import Base

class Prediction(Base):
    
    __tablename__ = "predictions"

    id:Mapped[int] = mapped_column(
        Integer,
        primary_key = True,
        index=True
    )
    
    prediction: Mapped[int] = mapped_column(Integer)
    wine_type:Mapped[str] = mapped_column(String(50))
    class_0_probability : Mapped[float] = mapped_column(Float)
    class_1_probability : Mapped[float] = mapped_column(Float)
    class_2_probability : Mapped[float] = mapped_column(Float)