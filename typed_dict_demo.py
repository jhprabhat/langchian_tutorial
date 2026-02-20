from typing import TypedDict

# It doesnot validate the data at runtime ex: if specified as string but int is assigned, it just helps in providing suggestion for better coding

class Person(TypedDict):
    name: str
    age: int

new_person:Person = {'name':"Ram","age":13}

print(new_person)