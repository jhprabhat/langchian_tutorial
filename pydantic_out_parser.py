from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from dotenv import load_dotenv
from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.prompts import PromptTemplate
from pydantic import BaseModel, Field

load_dotenv()

model1 = HuggingFaceEndpoint(repo_id="deepseek-ai/DeepSeek-R1-0528", task="text-generation",provider="auto",
    max_new_tokens=128)

model = ChatHuggingFace(llm = model1)

class Person(BaseModel):
    name: str=Field(description="name of the person")
    age: int = Field(gt=18, description='Age of the person')
    city: str = Field(description="Name of the city person belongs to")

parser = PydanticOutputParser(pydantic_object=Person)

template = PromptTemplate(
    template='Generate the name, age and city of random {place} person \n {format_instruction}',
    input_variables=['place'],
    partial_variables={'format_instruction':parser.get_format_instructions()}
)

# prompt = template.invoke({'place':'Pakistani'})

# result = model.invoke(prompt)

# final_result = parser.parse(result.content)

# Using Chain

chain = template | model | parser

final_result = chain.invoke({'place':'Pakistani'})

print(final_result)
 
