from isanlp_rst.parser import Parser

parser = Parser(
    hf_model_name="tchewik/isanlp_rst_v3",
    hf_model_version="rstdt",
    cuda_device=-1
)

text = """
I don't believe that endorsing the Nuclear Freeze Initiative
is the right step for California Common Cause.
Tempting as it may be, we shouldn't embrace every popular
issue that comes along.
"""

result = parser(text)

tree = result["rst"][0]

print("ROOT NODE:")
print(vars(tree))

print("\nRST TREE:")
tree.to_rs3("test_tree.rs3")