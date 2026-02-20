from langchain_openai import ChatOpenAI
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableLambda,RunnableSequence,RunnableParallel,RunnablePassthrough
from dotenv import load_dotenv

load_dotenv()

model = ChatOpenAI()
parser = StrOutputParser()
prompt1 = PromptTemplate(template="Write a joke on topic {topic}", input_variables=['topic'])

joke_squence = RunnableSequence(prompt1,model,parser)

parallel_chain = RunnableParallel({
    'joke': RunnablePassthrough(),
    'word_count': RunnableLambda(lambda x: len(x.split()))
})

final = RunnableSequence(joke_squence,parallel_chain)

print(final.invoke(['Cricket']))

print(final.get_graph().print_ascii())