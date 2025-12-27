import os
from fastmcp import FastMCP
from llama_cloud_services import LlamaParse
from llama_index.core import SimpleDirectoryReader

# เรียกใช้ Library ChromaDB เข้ามาในโปรเจกต์
import chromadb

from dotenv import load_dotenv

load_dotenv()

# ===== parse 1 =====
# กำหนดตัวแปรเก็บ Path (ที่อยู่) ว่าจะให้เซฟไฟล์ฐานข้อมูลไว้ที่โฟลเดอร์ไหน (ในที่นี้คือโฟลเดอร์ชื่อ chroma_db ที่อยู่ในโปรเจกต์)
PERSISTENT_DIR = "./chroma_db"
COLLECTION_NAME = "rag_mcp"
DATA_DIR = "./data"
LLAMA_CLOUD_API_KEY = os.getenv("LLAMA_CLOUD_API_KEY" , "")

mcp = FastMCP("RAG Server")

def init_chroma():
  # ข้อมูลจะถูก บันทึกลง Hard Disk (ตาม path ที่ระบุ) ปิดโปรแกรมเปิดใหม่ข้อมูลก็ยังอยู่
  client = chromadb.PersistentClient(path=PERSISTENT_DIR)

  # name="rag_mcp": ตั้งชื่อ ID ให้กลุ่มข้อมูลนี้ว่า "rag_mcp"
  collection = client.get_or_create_collection(name=COLLECTION_NAME)

  return collection

def get_chroma_client():
  return chromadb.PersistentClient(path=PERSISTENT_DIR)

# ===== parse 2 =====
@mcp.tool
def ingest_data_dir():
  
  """
  Initialize ChromaDB client and collection so that the user can query them later.
  """

  # เชื่อมต่อกับ Vector DB (Chroma) และเลือกตาราง (Collection) ที่จะใช้
  chroma_client = get_chroma_client()

  # ยอมล้างทิ้งทั้งหมด เพื่อความ "ชัวร์" ว่าข้อมูลใหม่จะ "สะอาด 100%" ไม่ตีกับของเก่า
  chroma_client.delete_collection(name=COLLECTION_NAME)

  collection = chroma_client.get_or_create_collection(name=COLLECTION_NAME)

  # นี่ไม่ใช่ตัวอ่าน PDF ธรรมดา แต่เป็น AI Parser ที่อ่านตาราง, กราฟ, หรือ Layout ยากๆ ใน PDF ให้ออกมาเป็น Text ที่สวยงาม (ต้องใช้ API Key เพราะประมวลผลบน Cloud)
  parser = LlamaParse(api_key=LLAMA_CLOUD_API_KEY, result_type="text")

  # สร้างกฎ (Mapping) บอกระบบว่า "ถ้าเจอไฟล์นามสกุล .pdf ให้ใช้ตัว parser (LlamaParse) ที่เตรียมไว้นะ" ส่วนไฟล์นามสกุลอื่น (เช่น .txt) ให้ใช้วิธีอ่านแบบ Default ไป
  file_extractor = {
      ".pdf": parser
  }

  # SimpleDirectoryReader(DATA_DIR): สั่งให้เข้าไปส่องดูไฟล์ทั้งหมดในโฟลเดอร์ ./data
  # file_extractor=...: แนบกฎการอ่านไฟล์
  # .load_data(): เริ่มปฏิบัติการ! วนลูปอ่านทุกไฟล์ แปลงข้อมูลดิบให้กลายเป็น List ของ Object Document (ที่มีเนื้อหา Text อยู่ข้างใน)
  documents = SimpleDirectoryReader(DATA_DIR, file_extractor=file_extractor).load_data()

  # วนลูปเพื่อยัดมันลง ChromaDB (ลง Disk) ทีละชิ้นครับ
  # documents=[doc.text] -> ChromaDB จะเอาข้อความตรงนี้ไปเข้ากระบวนการ Embedding ให้โดยอัตโนมัติ เพื่อใช้ในการค้นหาความหมาย
  # metadatas=[doc.metadata] -> มีประโยชน์มากเวลาเราอยาก Filter ข้อมูล (เช่น "ค้นหาเฉพาะข้อมูลจากไฟล์ report.pdf เท่านั้น")
  # ids=[doc.doc_id] -> Primary Key
  for doc in documents:
    collection.add(
        documents=[doc.text],
        metadatas=[doc.metadata],
        ids=[doc.doc_id]
    )

  final_count = collection.count()
  return f"Ingested {final_count} documents!"

  # return documents

# ===== parse 3 =====
# ฟังก์ชันนี้ทำหน้าที่ "ค้นหาเอกสารที่เกี่ยวข้อง" (Semantic Search) จาก ChromaDB
@mcp.tool
def query_documents(query : str , n_results : int = 2) -> str :
  """
  Query the vector database for documents similar to the query.
  """

  chroma_client = get_chroma_client();
  collection = chroma_client.get_collection(name=COLLECTION_NAME)

  results = collection.query(
      query_texts=[query] ,
      n_results=2,
      include=["metadatas", "documents", "distances"]
  )
  # results['documents'][0]

  if (len(results["documents"]) == 0 or not results["documents"][0]):
    return "No document found for query: '{query}'"


  # Format results
  formatted_results = []
  documents = results["documents"][0]
  metadatas = results["metadatas"][0] if results["metadatas"] else [{}] * len(documents)

  # Distance: ปกติ ChromaDB ส่งค่าเป็น "ระยะห่าง" (ยิ่งน้อยยิ่งเหมือน, 0 คือเหมือนเป๊ะ)
  distances = results["distances"][0] if results["distances"] else [0] * len(documents)

  # zip(documents, metadatas, distances) -> จับคู่ของ 3 อย่างที่เกี่ยวข้องกันให้มาอยู่เป็นชุดเดียวกัน (เนื้อหา A คู่กับ ชื่อไฟล์ A คู่กับ คะแนน A)
  # enumerate(...) -> "รันเลขข้อ" (1, 2, 3...) ให้กับผลลัพธ์แต่ละชุด จะได้รู้ว่าเป็นผลลัพธ์ลำดับที่เท่าไหร่
  for i, (doc, metadata, distance) in enumerate(zip(documents, metadatas, distances)):
      result_text = f"\n--- Result {i+1} ---\n"
      result_text += f"Content: {doc}\n"
      result_text += f"Source: {metadata.get('file_name', 'Unknown')}\n"
      result_text += f"Similarity Score: {1 - distance:.3f}\n"
      formatted_results.append(result_text)

  response = f"Found {len(documents)} relevant documents for query: '{query}' \n"
  response += "\n".join(formatted_results)

  # return results["documents"][0]
  return response

# ===== parse 4 =====
@mcp.tool
def get_db_status() -> str:
  """
  Get the status of the vector database.
  """

  chroma_client = get_chroma_client();
  collection = chroma_client.get_collection(name=COLLECTION_NAME)
  count = collection.count()
  
  return f"Dcoument status: {count} documents ingested."

if __name__ == "__main__":
    init_chroma()
    mcp.run("streamable-http");