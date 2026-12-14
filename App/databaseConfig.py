from sqlalchemy.orm import sessionmaker,declarative_base,relationship
from sqlalchemy import create_engine,Integer,String,Float,Column
from dotenv import load_dotenv
import os
load_dotenv()

db_url = os.getenv("SUPABASE_CONNECTION_URL")
engine = create_engine(db_url)
session = sessionmaker(autoflush=False,autocommit = False,bind = engine)




