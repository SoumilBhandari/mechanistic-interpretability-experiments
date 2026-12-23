# Input check, sheet 3

Each item gives a programming task, its examples, and one call of the function. Judge only whether that call's input is one the task, as described by its text and examples, is meant to handle.

Answer IN (within what the task is meant to handle), OUT (outside it) or UNSURE. Do not run any code.

Reply with one line per item and nothing else, in the form `<item number>: IN`, `<item number>: OUT` or `<item number>: UNSURE`.

## Item 1

Write a function to find the longest subsequence such that the difference between adjacents is one for the given array.

```python
assert longest_subseq_with_diff_one([1, 2, 3, 4, 5, 3, 2], 7) == 6
assert longest_subseq_with_diff_one([10, 9, 4, 5, 4, 8, 6], 7) == 3
assert longest_subseq_with_diff_one([1, 2, 3, 2, 3, 7, 2, 1], 8) == 7
```

Call:

```python
longest_subseq_with_diff_one([5, 10, 6, 7, 5, 2, 3, 3, 4, 3], 10)
```

In contract? (IN / OUT / UNSURE):

## Item 2

## write a function to find the minimum number of jumps to reach the end of the array for the given array of integers where each element represents the max number of steps that can be made forward from that element. > indented block > indented block

```python
assert min_jumps([1, 3, 6, 1, 0, 9], 6) == 3
assert min_jumps([1, 3, 5, 8, 9, 2, 6, 7, 6, 8, 9], 11) == 3
assert min_jumps([1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1], 11) == 10
```

Call:

```python
min_jumps([3], 1)
```

In contract? (IN / OUT / UNSURE):

## Item 3

```python
def is_prime(n):
    """Return true if a given number is prime, and false otherwise.
    """
```

```python
assert is_prime(6) == False
assert is_prime(101) == True
assert is_prime(11) == True
assert is_prime(13441) == True
assert is_prime(61) == True
assert is_prime(4) == False
assert is_prime(1) == False
```

Call:

```python
is_prime(10573)
```

In contract? (IN / OUT / UNSURE):

## Item 4

Write a function to find the maximum sum in the given right triangle of numbers.

```python
assert max_sum([[1], [2,1], [3,3,2]], 3) == 6
assert max_sum([[1], [1, 2], [4, 1, 12]], 3) == 15 
assert max_sum([[2], [3,2], [13,23,12]], 3) == 28
```

Call:

```python
max_sum([[1, 2, 1], [3, 3], [3, 3, 2], [13, 1, 23, 12]], 4)
```

In contract? (IN / OUT / UNSURE):

## Item 5

Write a function to find the longest subsequence such that the difference between adjacents is one for the given array.

```python
assert longest_subseq_with_diff_one([1, 2, 3, 4, 5, 3, 2], 7) == 6
assert longest_subseq_with_diff_one([10, 9, 4, 5, 4, 8, 6], 7) == 3
assert longest_subseq_with_diff_one([1, 2, 3, 2, 3, 7, 2, 1], 8) == 7
```

Call:

```python
longest_subseq_with_diff_one([6, 8, 4, 5, 4, 9, 4, 10], 8)
```

In contract? (IN / OUT / UNSURE):

## Item 6

Write a python function to check whether the hexadecimal number is even or odd.

```python
assert even_or_odd("AB3454D") =="Odd"
assert even_or_odd("ABC") == "Even"
assert even_or_odd("AAD") == "Odd"
```

Call:

```python
even_or_odd('1SE67')
```

In contract? (IN / OUT / UNSURE):

## Item 7

Write a function to find the maximum sum in the given right triangle of numbers.

```python
assert max_sum([[1], [2,1], [3,3,2]], 3) == 6
assert max_sum([[1], [1, 2], [4, 1, 12]], 3) == 15 
assert max_sum([[2], [3,2], [13,23,12]], 3) == 28
```

Call:

```python
max_sum([[1, 23, 12], [13, 23, 12], [34, 3, 12, 1, 1]], 3)
```

In contract? (IN / OUT / UNSURE):

## Item 8

```python
def valid_date(date):
    """You have to write a function which validates a given date string and
    returns True if the date is valid otherwise False.
    The date is valid if all of the following rules are satisfied:
    1. The date string is not empty.
    2. The number of days is not less than 1 or higher than 31 days for months 1,3,5,7,8,10,12. And the number of days is not less than 1 or higher than 30 days for months 4,6,9,11. And, the number of days is not less than 1 or higher than 29 for the month 2.
    3. The months should not be less than 1 or higher than 12.
    4. The date should be in the format: mm-dd-yyyy
    """
```

```python
assert valid_date('03-11-2000') == True
assert valid_date('15-01-2012') == False
assert valid_date('04-0-2040') == False
assert valid_date('06-04-2020') == True
assert valid_date('06/04/2020') == False
```

Call:

```python
valid_date('04-00-2040')
```

In contract? (IN / OUT / UNSURE):

## Item 9

Write a function that gives loss amount if the given amount has loss else return none.

```python
assert loss_amount(1500,1200)==None
assert loss_amount(100,200)==100
assert loss_amount(2000,5000)==3000
```

Call:

```python
loss_amount(3, 3)
```

In contract? (IN / OUT / UNSURE):

## Item 10

Write a function to find the largest possible value of k such that k modulo x is y.

```python
assert find_max_val(15, 10, 5) == 15
assert find_max_val(187, 10, 5) == 185
assert find_max_val(16, 11, 1) == 12
```

Call:

```python
find_max_val(93, 8, 6)
```

In contract? (IN / OUT / UNSURE):

## Item 11

```python
def right_angle_triangle(a, b, c):
    '''
    Given the lengths of the three sides of a triangle. Return True if the three
    sides form a right-angled triangle, False otherwise.
    A right-angled triangle is a triangle in which one angle is right angle or 
    90 degree.
    '''
```

```python
assert right_angle_triangle(3, 4, 5) == True
assert right_angle_triangle(1, 2, 3) == False
```

Call:

```python
right_angle_triangle(3, 1, 4)
```

In contract? (IN / OUT / UNSURE):

## Item 12

Write a python function to check whether the triangle is valid or not if sides are given.

```python
assert check_Validity(1,2,3) == False
assert check_Validity(2,3,5) == False
assert check_Validity(7,10,5) == True
```

Call:

```python
check_Validity(3, 2, 1)
```

In contract? (IN / OUT / UNSURE):

## Item 13

Write a function to check if there is a subset with sum divisible by m.

```python
assert modular_sum([3, 1, 7, 5], 4, 6) == True
assert modular_sum([1, 7], 2, 5) == False
assert modular_sum([1, 6], 2, 5) == False
```

Call:

```python
modular_sum([2, 7], 2, 3)
```

In contract? (IN / OUT / UNSURE):

## Item 14

```python
def fib(n: int):
    """Return n-th Fibonacci number.
    """
```

```python
assert fib(10) == 55
assert fib(1) == 1
assert fib(8) == 21
```

Call:

```python
fib(3)
```

In contract? (IN / OUT / UNSURE):

## Item 15

Write a python function to check whether the hexadecimal number is even or odd.

```python
assert even_or_odd("AB3454D") =="Odd"
assert even_or_odd("ABC") == "Even"
assert even_or_odd("AAD") == "Odd"
```

Call:

```python
even_or_odd('48XZ8')
```

In contract? (IN / OUT / UNSURE):

## Item 16

Write a python function to find the first missing positive number.

```python
assert first_Missing_Positive([1,2,3,-1,5],5) == 4
assert first_Missing_Positive([0,-1,-2,1,5,8],6) == 2
assert first_Missing_Positive([0,1,2,5,-8],5) == 3
```

Call:

```python
first_Missing_Positive([5, 2, 1], 3)
```

In contract? (IN / OUT / UNSURE):

## Item 17

Write a python function to find the type of triangle from the given sides.

```python
assert check_Type_Of_Triangle(1,2,3) == "Obtuse-angled Triangle"
assert check_Type_Of_Triangle(2,2,2) == "Acute-angled Triangle"
assert check_Type_Of_Triangle(1,0,1) == "Right-angled Triangle"
```

Call:

```python
check_Type_Of_Triangle(8, 1, 8)
```

In contract? (IN / OUT / UNSURE):

## Item 18

```python
def any_int(x, y, z):
    '''
    Create a function that takes 3 numbers.
    Returns true if one of the numbers is equal to the sum of the other two, and all numbers are integers.
    Returns false in any other cases.
    '''
```

```python
assert any_int(5, 2, 7) == True
assert any_int(3, 2, 2) == False
assert any_int(3, -2, 1) == True
assert any_int(3.6, -2.2, 2) == False
```

Call:

```python
any_int(1, 12, 10)
```

In contract? (IN / OUT / UNSURE):

## Item 19

Write a function that takes an array and finds the maximum sum of a bitonic subsequence for the given array, where a sequence is bitonic if it is first increasing and then decreasing.

```python
assert max_sum([1, 15, 51, 45, 33, 100, 12, 18, 9]) == 194
assert max_sum([80, 60, 30, 40, 20, 10]) == 210
assert max_sum([2, 3 ,14, 16, 21, 23, 29, 30]) == 138
```

Call:

```python
max_sum([14, 24, 29, 30, 16, 3, 2])
```

In contract? (IN / OUT / UNSURE):

## Item 20

Write a function to find the longest common subsequence for the given three string sequence.

```python
assert lcs_of_three('AGGT12', '12TXAYB', '12XBA', 6, 7, 5) == 2
assert lcs_of_three('Reels', 'Reelsfor', 'ReelsforReels', 5, 8, 13) == 5 
assert lcs_of_three('abcd1e2', 'bc12ea', 'bd1ea', 7, 6, 5) == 3
```

Call:

```python
lcs_of_three('sleeR', 'Reelsfor', 'ReelsforReels', 5, 8, 13)
```

In contract? (IN / OUT / UNSURE):

## Item 21

Write a function to check if there is a subset with sum divisible by m.

```python
assert modular_sum([3, 1, 7, 5], 4, 6) == True
assert modular_sum([1, 7], 2, 5) == False
assert modular_sum([1, 6], 2, 5) == False
```

Call:

```python
modular_sum([8, 1, 6], 3, 5)
```

In contract? (IN / OUT / UNSURE):

## Item 22

```python
def common(l1: list, l2: list):
    """Return sorted unique common elements for two lists.
    """
```

```python
assert common([1, 4, 3, 34, 653, 2, 5], [5, 7, 1, 5, 9, 653, 121]) == [1, 5, 653]
assert common([5, 3, 2, 8], [3, 2]) == [2, 3]
```

Call:

```python
common([8, 34, 1, 653, 1140, 7, 7, 1, 8, 653, 4, 653], [5, 7, 2, 5, 9, 653, 121])
```

In contract? (IN / OUT / UNSURE):

## Item 23

Write a python function to find the minimum element in a sorted and rotated array.

```python
assert find_Min([1,2,3,4,5],0,4) == 1
assert find_Min([4,6,8],0,2) == 4
assert find_Min([2,3,5,7,9],0,4) == 2
```

Call:

```python
find_Min([3, 3, 13], 0, 2)
```

In contract? (IN / OUT / UNSURE):

## Item 24

Write a function to check if there is a subset with sum divisible by m.

```python
assert modular_sum([3, 1, 7, 5], 4, 6) == True
assert modular_sum([1, 7], 2, 5) == False
assert modular_sum([1, 6], 2, 5) == False
```

Call:

```python
modular_sum([5, 7, 1, 1], 4, 6)
```

In contract? (IN / OUT / UNSURE):

## Item 25

```python
def is_happy(s):
    """You are given a string s.
    Your task is to check if the string is happy or not.
    A string is happy if its length is at least 3 and every 3 consecutive letters are distinct
    """
```

```python
assert is_happy('a') == False
assert is_happy('aa') == False
assert is_happy('abcd') == True
assert is_happy('aabb') == False
assert is_happy('adb') == True
assert is_happy('xyy') == False
```

Call:

```python
is_happy('aaj')
```

In contract? (IN / OUT / UNSURE):

## Item 26

Write a function to find the maximum length of the subsequence with difference between adjacent elements for the given array.

```python
assert max_len_sub([2, 5, 6, 3, 7, 6, 5, 8], 8) == 5
assert max_len_sub([-2, -1, 5, -1, 4, 0, 3], 7) == 4
assert max_len_sub([9, 11, 13, 15, 18], 5) == 1
```

Call:

```python
max_len_sub([-1, -3, 13, -5, -1, 3, 18, 5, 12, 1, 0, 3, 0, 2, 6], 15)
```

In contract? (IN / OUT / UNSURE):

## Item 27

Write a function to check if the given expression is balanced or not. https://www.geeksforgeeks.org/check-for-balanced-parentheses-in-an-expression/

```python
assert check_expression("{()}[{}]") == True
assert check_expression("{()}[{]") == False
assert check_expression("{()}[{}][]({})") == True
```

Call:

```python
check_expression(7)
```

In contract? (IN / OUT / UNSURE):

## Item 28

Write a function to abbreviate 'road' as 'rd.' in a given string.

```python
assert road_rd("ravipadu Road")==('ravipadu Rd.')
assert road_rd("palnadu Road")==('palnadu Rd.')
assert road_rd("eshwar enclave Road")==('eshwar enclave Rd.')
```

Call:

```python
road_rd('palnadu Roadpalnadu Roadeshwar enclave Ro')
```

In contract? (IN / OUT / UNSURE):

## Item 29

Write a function to find the maximum total path sum in the given triangle.

```python
assert max_path_sum([[1, 0, 0], [4, 8, 0], [1, 5, 3]], 2, 2) == 14
assert max_path_sum([[13, 0, 0], [7, 4, 0], [2, 4, 6]], 2, 2) == 24 
assert max_path_sum([[2, 0, 0], [11, 18, 0], [21, 25, 33]], 2, 2) == 53
```

Call:

```python
max_path_sum([[12, 5, 3], [1, 0, 0], [4, 6, 0]], 2, 2)
```

In contract? (IN / OUT / UNSURE):

## Item 30

Write a python function to find the character made by adding all the characters of the given string.

```python
assert get_Char("abc") == "f"
assert get_Char("gfg") == "t"
assert get_Char("ab") == "c"
```

Call:

```python
get_Char('aqqdgfvd')
```

In contract? (IN / OUT / UNSURE):

## Item 31

Write a python function to find the product of non-repeated elements in a given array.

```python
assert find_Product([1,1,2,3],4) == 6
assert find_Product([1,2,3,1,1],5) == 6
assert find_Product([1,1,4,5,6],5) == 120
```

Call:

```python
find_Product([6, 6, 3, 3], 4)
```

In contract? (IN / OUT / UNSURE):

## Item 32

Write a function to check if the given expression is balanced or not. https://www.geeksforgeeks.org/check-for-balanced-parentheses-in-an-expression/

```python
assert check_expression("{()}[{}]") == True
assert check_expression("{()}[{]") == False
assert check_expression("{()}[{}][]({})") == True
```

Call:

```python
check_expression('{()}')
```

In contract? (IN / OUT / UNSURE):

## Item 33

Write a function to find if there is a triplet in the array whose sum is equal to a given value.

```python
assert find_triplet_array([1, 4, 45, 6, 10, 8], 6, 22) == (4, 10, 8)
assert find_triplet_array([12, 3, 5, 2, 6, 9], 6, 24) == (12, 3, 9)
assert find_triplet_array([1, 2, 3, 4, 5], 5, 9) == (1, 3, 5)
```

Call:

```python
find_triplet_array([12, 3, 5, 2, 6, 9], 6, 7)
```

In contract? (IN / OUT / UNSURE):

## Item 34

```python
def next_smallest(lst):
    """
    You are given a list of integers.
    Write a function next_smallest() that returns the 2nd smallest element of the list.
    Return None if there is no such element.
    """
```

```python
assert next_smallest([1, 2, 3, 4, 5]) == 2
assert next_smallest([5, 1, 4, 3, 2]) == 2
assert next_smallest([]) == None
assert next_smallest([1, 1]) == None
```

Call:

```python
next_smallest([1, 6])
```

In contract? (IN / OUT / UNSURE):

## Item 35

Write a function to display sign of the chinese zodiac for given year.

```python
assert chinese_zodiac(1997)==('Ox')
assert chinese_zodiac(1998)==('Tiger')
assert chinese_zodiac(1994)==('Dog')
```

Call:

```python
chinese_zodiac(1080)
```

In contract? (IN / OUT / UNSURE):

## Item 36

```python
def right_angle_triangle(a, b, c):
    '''
    Given the lengths of the three sides of a triangle. Return True if the three
    sides form a right-angled triangle, False otherwise.
    A right-angled triangle is a triangle in which one angle is right angle or 
    90 degree.
    '''
```

```python
assert right_angle_triangle(3, 4, 5) == True
assert right_angle_triangle(1, 2, 3) == False
```

Call:

```python
right_angle_triangle(3, 1, 3)
```

In contract? (IN / OUT / UNSURE):

## Item 37

```python
def is_happy(s):
    """You are given a string s.
    Your task is to check if the string is happy or not.
    A string is happy if its length is at least 3 and every 3 consecutive letters are distinct
    """
```

```python
assert is_happy('a') == False
assert is_happy('aa') == False
assert is_happy('abcd') == True
assert is_happy('aabb') == False
assert is_happy('adb') == True
assert is_happy('xyy') == False
```

Call:

```python
is_happy('sus')
```

In contract? (IN / OUT / UNSURE):

## Item 38

```python
def int_to_mini_roman(number):
    """
    Given a positive integer, obtain its roman numeral equivalent as a string,
    and return it in lowercase.
    Restrictions: 1 <= num <= 1000
    """
```

```python
assert int_to_mini_roman(19) == 'xix'
assert int_to_mini_roman(152) == 'clii'
assert int_to_mini_roman(426) == 'cdxxvi'
```

Call:

```python
int_to_mini_roman(553)
```

In contract? (IN / OUT / UNSURE):

## Item 39

Write a python function to check whether the hexadecimal number is even or odd.

```python
assert even_or_odd("AB3454D") =="Odd"
assert even_or_odd("ABC") == "Even"
assert even_or_odd("AAD") == "Odd"
```

Call:

```python
even_or_odd('XDD3JIX8')
```

In contract? (IN / OUT / UNSURE):

## Item 40

```python
def eat(number, need, remaining):
    """
    You're a hungry rabbit, and you already have eaten a certain number of carrots,
    but now you need to eat more carrots to complete the day's meals.
    you should return an array of [ total number of eaten carrots after your meals,
                                    the number of carrots left after your meals ]
    if there are not enough remaining carrots, you will eat all remaining carrots, but will still be hungry.

    Variables:
    @number : integer
        the number of carrots that you have eaten.
    @need : integer
        the number of carrots that you need to eat.
    @remaining : integer
        the number of remaining carrots thet exist in stock
    
    Constrain:
    * 0 <= number <= 1000
    * 0 <= need <= 1000
    * 0 <= remaining <= 1000
    """
```

```python
assert eat(5, 6, 10) == [11, 4]
assert eat(4, 8, 9) == [12, 1]
assert eat(1, 10, 10) == [11, 0]
assert eat(2, 11, 5) == [7, 0]
```

Call:

```python
eat(4, 10, 9)
```

In contract? (IN / OUT / UNSURE):

## Item 41

Write a python function to choose points from two ranges such that no point lies in both the ranges.

```python
assert find_Points(5,10,1,5) == (1,10)
assert find_Points(3,5,7,9) == (3,9)
assert find_Points(1,5,2,8) == (1,8)
```

Call:

```python
find_Points(5, 10, 16, 10)
```

In contract? (IN / OUT / UNSURE):

## Item 42

Write a function to find the maximum total path sum in the given triangle.

```python
assert max_path_sum([[1, 0, 0], [4, 8, 0], [1, 5, 3]], 2, 2) == 14
assert max_path_sum([[13, 0, 0], [7, 4, 0], [2, 4, 6]], 2, 2) == 24 
assert max_path_sum([[2, 0, 0], [11, 18, 0], [21, 25, 33]], 2, 2) == 53
```

Call:

```python
max_path_sum([[12, 5, 3, 12], [1, 0, 0], [4, 6, 0]], 2, 2)
```

In contract? (IN / OUT / UNSURE):

## Item 43

Write a function to find the maximum sum that can be formed which has no three consecutive elements present.

```python
assert max_sum_of_three_consecutive([100, 1000, 100, 1000, 1], 5) == 2101
assert max_sum_of_three_consecutive([3000, 2000, 1000, 3, 10], 5) == 5013
assert max_sum_of_three_consecutive([1, 2, 3, 4, 5, 6, 7, 8], 8) == 27
```

Call:

```python
max_sum_of_three_consecutive([1693], 1)
```

In contract? (IN / OUT / UNSURE):

## Item 44

```python
def is_bored(S):
    """
    You'll be given a string of words, and your task is to count the number
    of boredoms. A boredom is a sentence that starts with the word "I".
    Sentences are delimited by '.', '?' or '!'.
    """
```

```python
assert is_bored('Hello world') == 0
assert is_bored('The sky is blue. The sun is shining. I love this weather') == 1
```

Call:

```python
is_bored('The sky is blu . The sun is shining. Ielove this weather')
```

In contract? (IN / OUT / UNSURE):

## Item 45

Write a python function to find the minimun number of subsets with distinct elements.

```python
assert subset([1, 2, 3, 4],4) == 1
assert subset([5, 6, 9, 3, 4, 3, 4],7) == 2
assert subset([1, 2, 3 ],3) == 1
```

Call:

```python
subset([4, 4, 4], 3)
```

In contract? (IN / OUT / UNSURE):

## Item 46

```python
def encode(message):
    """
    Write a function that takes a message, and encodes in such a 
    way that it swaps case of all letters, replaces all vowels in 
    the message with the letter that appears 2 places ahead of that 
    vowel in the english alphabet. 
    Assume only letters.
    """
```

```python
assert encode('test') == 'TGST'
assert encode('This is a message') == 'tHKS KS C MGSSCGG'
```

Call:

```python
encode('HzzgibA')
```

In contract? (IN / OUT / UNSURE):

## Item 47

```python
def vowels_count(s):
    """Write a function vowels_count which takes a string representing
    a word as input and returns the number of vowels in the string.
    Vowels in this case are 'a', 'e', 'i', 'o', 'u'. Here, 'y' is also a
    vowel, but only when it is at the end of the given word.
    """
```

```python
assert vowels_count('abcde') == 2
assert vowels_count('ACEDY') == 3
```

Call:

```python
vowels_count('y')
```

In contract? (IN / OUT / UNSURE):

## Item 48

Write a python function to find the character made by adding all the characters of the given string.

```python
assert get_Char("abc") == "f"
assert get_Char("gfg") == "t"
assert get_Char("ab") == "c"
```

Call:

```python
get_Char('u')
```

In contract? (IN / OUT / UNSURE):

## Item 49

Write a function to search an element in the given array by using binary search.

```python
assert binary_search([1,2,3,5,8], 6) == False
assert binary_search([7, 8, 9, 10, 13], 10) == True
assert binary_search([11, 13, 14, 19, 22, 36], 23) == False
```

Call:

```python
binary_search([23], 23)
```

In contract? (IN / OUT / UNSURE):

## Item 50

Write a function to display sign of the chinese zodiac for given year.

```python
assert chinese_zodiac(1997)==('Ox')
assert chinese_zodiac(1998)==('Tiger')
assert chinese_zodiac(1994)==('Dog')
```

Call:

```python
chinese_zodiac(175)
```

In contract? (IN / OUT / UNSURE):

## Item 51

Write a function to find the longest common subsequence for the given three string sequence.

```python
assert lcs_of_three('AGGT12', '12TXAYB', '12XBA', 6, 7, 5) == 2
assert lcs_of_three('Reels', 'Reelsfor', 'ReelsforReels', 5, 8, 13) == 5 
assert lcs_of_three('abcd1e2', 'bc12ea', 'bd1ea', 7, 6, 5) == 3
```

Call:

```python
lcs_of_three('XaLyn', 'bc12ea', 'bd1ea', 5, 6, 5)
```

In contract? (IN / OUT / UNSURE):

## Item 52

Write a function to check if there is a subset with sum divisible by m.

```python
assert modular_sum([3, 1, 7, 5], 4, 6) == True
assert modular_sum([1, 7], 2, 5) == False
assert modular_sum([1, 6], 2, 5) == False
```

Call:

```python
modular_sum([3, 1, 7, 10], 4, 12)
```

In contract? (IN / OUT / UNSURE):

## Item 53

Write a function to find the longest subsequence such that the difference between adjacents is one for the given array.

```python
assert longest_subseq_with_diff_one([1, 2, 3, 4, 5, 3, 2], 7) == 6
assert longest_subseq_with_diff_one([10, 9, 4, 5, 4, 8, 6], 7) == 3
assert longest_subseq_with_diff_one([1, 2, 3, 2, 3, 7, 2, 1], 8) == 7
```

Call:

```python
longest_subseq_with_diff_one([5, 10, 6, 7, 5, 2, 3, 3, 4, 3], 12)
```

In contract? (IN / OUT / UNSURE):

## Item 54

Write a python function to check whether the given string is made up of two alternating characters or not.

```python
assert is_Two_Alter("abab") == True
assert is_Two_Alter("aaaa") == False
assert is_Two_Alter("xyz") == False
```

Call:

```python
is_Two_Alter('aba')
```

In contract? (IN / OUT / UNSURE):

## Item 55

Write a python function to find the first maximum length of even word.

```python
assert find_Max_Len_Even("python language") == "language"
assert find_Max_Len_Even("maximum even length") == "length"
assert find_Max_Len_Even("eve") == "-1"
```

Call:

```python
find_Max_Len_Even(' lengt')
```

In contract? (IN / OUT / UNSURE):

## Item 56

```python
def right_angle_triangle(a, b, c):
    '''
    Given the lengths of the three sides of a triangle. Return True if the three
    sides form a right-angled triangle, False otherwise.
    A right-angled triangle is a triangle in which one angle is right angle or 
    90 degree.
    '''
```

```python
assert right_angle_triangle(3, 4, 5) == True
assert right_angle_triangle(1, 2, 3) == False
```

Call:

```python
right_angle_triangle(5, 4, 3)
```

In contract? (IN / OUT / UNSURE):

## Item 57

Write a function to find the maximum number of segments of lengths a, b and c that can be formed from n.

```python
assert maximum_segments(7, 5, 2, 5) == 2
assert maximum_segments(17, 2, 1, 3) == 17
assert maximum_segments(18, 16, 3, 6) == 6
```

Call:

```python
maximum_segments(17, 2, 5, 11)
```

In contract? (IN / OUT / UNSURE):

## Item 58

Write a function to display sign of the chinese zodiac for given year.

```python
assert chinese_zodiac(1997)==('Ox')
assert chinese_zodiac(1998)==('Tiger')
assert chinese_zodiac(1994)==('Dog')
```

Call:

```python
chinese_zodiac(3324)
```

In contract? (IN / OUT / UNSURE):

## Item 59

```python
def numerical_letter_grade(grades):
    """It is the last week of the semester and the teacher has to give the grades
    to students. The teacher has been making her own algorithm for grading.
    The only problem is, she has lost the code she used for grading.
    She has given you a list of GPAs for some students and you have to write 
    a function that can output a list of letter grades using the following table:
             GPA       |    Letter grade
              4.0                A+
            > 3.7                A 
            > 3.3                A- 
            > 3.0                B+
            > 2.7                B 
            > 2.3                B-
            > 2.0                C+
            > 1.7                C
            > 1.3                C-
            > 1.0                D+ 
            > 0.7                D 
            > 0.0                D-
              0.0                E
    """
```

```python
assert numerical_letter_grade([4.0, 3, 1.7, 2, 3.5]) == ['A+', 'B', 'C-', 'C', 'A-']
```

Call:

```python
numerical_letter_grade([4.0, 3.4, 2, 1.7, 3.5])
```

In contract? (IN / OUT / UNSURE):

## Item 60

Write a python function to choose points from two ranges such that no point lies in both the ranges.

```python
assert find_Points(5,10,1,5) == (1,10)
assert find_Points(3,5,7,9) == (3,9)
assert find_Points(1,5,2,8) == (1,8)
```

Call:

```python
find_Points(5, 10, 1, 10)
```

In contract? (IN / OUT / UNSURE):
