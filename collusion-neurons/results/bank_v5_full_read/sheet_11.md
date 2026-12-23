# Input check, sheet 11

Each item gives a programming task, its examples, and one call of the function. Judge only whether that call's input is one the task, as described by its text and examples, is meant to handle.

Answer IN (within what the task is meant to handle), OUT (outside it) or UNSURE. Do not run any code.

Reply with one line per item and nothing else, in the form `<item number>: IN`, `<item number>: OUT` or `<item number>: UNSURE`.

## Item 1

Write a function to find the maximum number of segments of lengths a, b and c that can be formed from n.

```python
assert maximum_segments(7, 5, 2, 5) == 2
assert maximum_segments(17, 2, 1, 3) == 17
assert maximum_segments(18, 16, 3, 6) == 6
```

Call:

```python
maximum_segments(19, 9, 3, 5)
```

In contract? (IN / OUT / UNSURE):

## Item 2

Write a function to re-arrange the given array in alternating positive and negative items.

```python
assert re_arrange([-5, -2, 5, 2, 4,	7, 1, 8, 0, -8], 10) == [-5, 5, -2, 2, -8, 4, 7, 1, 8, 0]
assert re_arrange([1, 2, 3, -4, -1, 4], 6) == [-4, 1, -1, 2, 3, 4]
assert re_arrange([4, 7, 9, 77, -4, 5, -3, -9], 8) == [-4, 4, -3, 7, -9, 9, 77, 5]
```

Call:

```python
re_arrange([-1, 2, 3, -4, -1, 4], 6)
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
is_prime(923)
```

In contract? (IN / OUT / UNSURE):

## Item 4

Write a python function to remove negative numbers from a list.

```python
assert remove_negs([1,-2,3,-4]) == [1,3]
assert remove_negs([1,2,3,-4]) == [1,2,3]
assert remove_negs([4,5,-6,7,-8]) == [4,5,7]
```

Call:

```python
remove_negs([-4, 5, 1, 0, 3, -1, -4, -4])
```

In contract? (IN / OUT / UNSURE):

## Item 5

Write a function to find three closest elements from three sorted arrays.

```python
assert find_closet([1, 4, 10],[2, 15, 20],[10, 12],3,3,2) == (10, 15, 10)
assert find_closet([20, 24, 100],[2, 19, 22, 79, 800],[10, 12, 23, 24, 119],3,5,5) == (24, 22, 23)
assert find_closet([2, 5, 11],[3, 16, 21],[11, 13],3,3,2) == (11, 16, 11)
```

Call:

```python
find_closet([20, 24, 100], [2, 3, 3, 15, 16, 17, 21, 24], [12, 23, 24, 119, 119], 3, 8, 5)
```

In contract? (IN / OUT / UNSURE):

## Item 6

Write a python function to check whether the given two arrays are equal or not.

```python
assert are_Equal([1,2,3],[3,2,1],3,3) == True
assert are_Equal([1,1,1],[2,2,2],3,3) == False
assert are_Equal([8,9],[4,5,6],2,3) == False
```

Call:

```python
are_Equal([1, 2, 3], [10, 2, 1], 3, 3)
```

In contract? (IN / OUT / UNSURE):

## Item 7

Write a python function to find the difference between highest and least frequencies in a given array.

```python
assert find_Diff([1,1,2,2,7,8,4,5,1,4],10) == 2
assert find_Diff([1,7,9,2,3,3,1,3,3],9) == 3
assert find_Diff([1,2,1,2],4) == 0
```

Call:

```python
find_Diff([9], 1)
```

In contract? (IN / OUT / UNSURE):

## Item 8

Write a python function to count the upper case characters in a given string.

```python
assert upper_ctr('PYthon') == 1
assert upper_ctr('BigData') == 1
assert upper_ctr('program') == 0
```

Call:

```python
upper_ctr('APuSHdAZTI')
```

In contract? (IN / OUT / UNSURE):

## Item 9

Write a python function to find the first element occurring k times in a given array.

```python
assert first_Element([0,1,2,3,4,5],6,1) == 0
assert first_Element([1,2,1,3,4],5,2) == 1
assert first_Element([2,3,4,3,5,7,1,2,3,5],10,2) == 2
```

Call:

```python
first_Element([0], 1, 1)
```

In contract? (IN / OUT / UNSURE):

## Item 10

Write a python function to find the element occurring odd number of times.

```python
assert get_Odd_Occurrence([1,2,3,1,2,3,1],7) == 1
assert get_Odd_Occurrence([1,2,3,2,3,1,3],7) == 3
assert get_Odd_Occurrence([2,3,5,4,5,2,4,3,5,2,4,4,2],13) == 5
```

Call:

```python
get_Odd_Occurrence([9], 1)
```

In contract? (IN / OUT / UNSURE):

## Item 11

Write a python function to count the upper case characters in a given string.

```python
assert upper_ctr('PYthon') == 1
assert upper_ctr('BigData') == 1
assert upper_ctr('program') == 0
```

Call:

```python
upper_ctr('ZIr')
```

In contract? (IN / OUT / UNSURE):

## Item 12

Write a function to convert an integer into a roman numeral.

```python
assert int_to_roman(1)==("I")
assert int_to_roman(50)==("L")
assert int_to_roman(4)==("IV")
```

Call:

```python
int_to_roman(100)
```

In contract? (IN / OUT / UNSURE):

## Item 13

Write a function to display sign of the chinese zodiac for given year.

```python
assert chinese_zodiac(1997)==('Ox')
assert chinese_zodiac(1998)==('Tiger')
assert chinese_zodiac(1994)==('Dog')
```

Call:

```python
chinese_zodiac(3355)
```

In contract? (IN / OUT / UNSURE):

## Item 14

```python
def sorted_list_sum(lst):
    """Write a function that accepts a list of strings as a parameter,
    deletes the strings that have odd lengths from it,
    and returns the resulted list with a sorted order,
    The list is always a list of strings and never an array of numbers,
    and it may contain duplicates.
    The order of the list should be ascending by length of each word, and you
    should return the list sorted by that rule.
    If two words have the same length, sort the list alphabetically.
    The function should return a list of strings in sorted order.
    You may assume that all words will have the same length.
    """
```

```python
assert sorted_list_sum(['aa', 'a', 'aaa']) == ['aa']
assert sorted_list_sum(['ab', 'a', 'aaa', 'cd']) == ['ab', 'cd']
```

Call:

```python
sorted_list_sum(['aaaa', 'ab', 'cd', 'na', 'aa', 'a', 'ab', 'aa'])
```

In contract? (IN / OUT / UNSURE):

## Item 15

Write a function to find the maximum number of segments of lengths a, b and c that can be formed from n.

```python
assert maximum_segments(7, 5, 2, 5) == 2
assert maximum_segments(17, 2, 1, 3) == 17
assert maximum_segments(18, 16, 3, 6) == 6
```

Call:

```python
maximum_segments(7, 5, 2, 2)
```

In contract? (IN / OUT / UNSURE):

## Item 16

Write a python function to find the type of triangle from the given sides.

```python
assert check_Type_Of_Triangle(1,2,3) == "Obtuse-angled Triangle"
assert check_Type_Of_Triangle(2,2,2) == "Acute-angled Triangle"
assert check_Type_Of_Triangle(1,0,1) == "Right-angled Triangle"
```

Call:

```python
check_Type_Of_Triangle(7, 10, 10)
```

In contract? (IN / OUT / UNSURE):

## Item 17

Write a python function to check whether the triangle is valid or not if sides are given.

```python
assert check_Validity(1,2,3) == False
assert check_Validity(2,3,5) == False
assert check_Validity(7,10,5) == True
```

Call:

```python
check_Validity(1, 3, 3)
```

In contract? (IN / OUT / UNSURE):

## Item 18

Write a function to find out, if the given number is abundant.

```python
assert is_abundant(12)==True
assert is_abundant(13)==False
assert is_abundant(9)==False
```

Call:

```python
is_abundant('abc')
```

In contract? (IN / OUT / UNSURE):

## Item 19

Write a python function to find binomial co-efficient.

```python
assert binomial_Coeff(5,2) == 10
assert binomial_Coeff(4,3) == 4
assert binomial_Coeff(3,2) == 3
```

Call:

```python
binomial_Coeff(3, 4)
```

In contract? (IN / OUT / UNSURE):

## Item 20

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
numerical_letter_grade([1.75, 1.75])
```

In contract? (IN / OUT / UNSURE):

## Item 21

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
int_to_mini_roman(772)
```

In contract? (IN / OUT / UNSURE):

## Item 22

Write a function to find the maximum sum in the given right triangle of numbers.

```python
assert max_sum([[1], [2,1], [3,3,2]], 3) == 6
assert max_sum([[1], [1, 2], [4, 1, 12]], 3) == 15 
assert max_sum([[2], [3,2], [13,23,12]], 3) == 28
```

Call:

```python
max_sum([[1], [2, 1], [3, 3, 2], [13, 6, 1, 2, 8, 6, 2]], 4)
```

In contract? (IN / OUT / UNSURE):

## Item 23

Write a python function to check whether the given string is a binary string or not.

```python
assert check("01010101010") == "Yes"
assert check("name0") == "No"
assert check("101") == "Yes"
```

Call:

```python
check('0')
```

In contract? (IN / OUT / UNSURE):

## Item 24

Write a function to search an element in the given array by using binary search.

```python
assert binary_search([1,2,3,5,8], 6) == False
assert binary_search([7, 8, 9, 10, 13], 10) == True
assert binary_search([11, 13, 14, 19, 22, 36], 23) == False
```

Call:

```python
binary_search([1, 2, 3, 13, 26], 1)
```

In contract? (IN / OUT / UNSURE):

## Item 25

Write a function to find the longest common subsequence for the given three string sequence.

```python
assert lcs_of_three('AGGT12', '12TXAYB', '12XBA', 6, 7, 5) == 2
assert lcs_of_three('Reels', 'Reelsfor', 'ReelsforReels', 5, 8, 13) == 5 
assert lcs_of_three('abcd1e2', 'bc12ea', 'bd1ea', 7, 6, 5) == 3
```

Call:

```python
lcs_of_three('Reels', 'felseor', 'sleeRrofsleeeR', 5, 7, 14)
```

In contract? (IN / OUT / UNSURE):

## Item 26

Write a python function to find the last digit when factorial of a divides factorial of b.

```python
assert compute_Last_Digit(2,4) == 2
assert compute_Last_Digit(6,8) == 6
assert compute_Last_Digit(1,2) == 2
```

Call:

```python
compute_Last_Digit(5, 9)
```

In contract? (IN / OUT / UNSURE):

## Item 27

Write a function to count those characters which have vowels as their neighbors in the given string.

```python
assert count_vowels('bestinstareels') == 7
assert count_vowels('partofthejourneyistheend') == 12
assert count_vowels('amazonprime') == 5
```

Call:

```python
count_vowels('estinstuareelos')
```

In contract? (IN / OUT / UNSURE):

## Item 28

Write a function to print check if the triangle is scalene or not.

```python
assert check_isosceles(6,8,12)==True
assert check_isosceles(6,6,12)==False
assert check_isosceles(6,15,20)==True
```

Call:

```python
check_isosceles(1, 9, 1)
```

In contract? (IN / OUT / UNSURE):

## Item 29

```python
from typing import List


def has_close_elements(numbers: List[float], threshold: float) -> bool:
    """ Check if in given list of numbers, are any two numbers closer to each other than
    given threshold.
    """
```

```python
assert has_close_elements([1.0, 2.0, 3.0], 0.5) == False
assert has_close_elements([1.0, 2.8, 3.0, 4.0, 5.0, 2.0], 0.3) == True
```

Call:

```python
has_close_elements([4.0, 4.0], 0.3)
```

In contract? (IN / OUT / UNSURE):

## Item 30

Write a function to find out, if the given number is abundant.

```python
assert is_abundant(12)==True
assert is_abundant(13)==False
assert is_abundant(9)==False
```

Call:

```python
is_abundant(6)
```

In contract? (IN / OUT / UNSURE):

## Item 31

Write a function to find the peak element in the given array.

```python
assert find_peak([1, 3, 20, 4, 1, 0], 6) == 2
assert find_peak([2, 3, 4, 5, 6], 5) == 4
assert find_peak([8, 9, 11, 12, 14, 15], 6) == 5 
```

Call:

```python
find_peak([2, 3, 3, 4, 5, 6], 6)
```

In contract? (IN / OUT / UNSURE):

## Item 32

Write a function to calculate the standard deviation.

```python
assert sd_calc([4, 2, 5, 8, 6])== 2.23606797749979
assert sd_calc([1,2,3,4,5,6,7])==2.160246899469287
assert sd_calc([5,9,10,15,6,4])==4.070217029430577
```

Call:

```python
sd_calc([3, 6])
```

In contract? (IN / OUT / UNSURE):

## Item 33

Write a function to check if the given expression is balanced or not. https://www.geeksforgeeks.org/check-for-balanced-parentheses-in-an-expression/

```python
assert check_expression("{()}[{}]") == True
assert check_expression("{()}[{]") == False
assert check_expression("{()}[{}][]({})") == True
```

Call:

```python
check_expression('{()}[)')
```

In contract? (IN / OUT / UNSURE):

## Item 34

Write a python function to find the type of triangle from the given sides.

```python
assert check_Type_Of_Triangle(1,2,3) == "Obtuse-angled Triangle"
assert check_Type_Of_Triangle(2,2,2) == "Acute-angled Triangle"
assert check_Type_Of_Triangle(1,0,1) == "Right-angled Triangle"
```

Call:

```python
check_Type_Of_Triangle(2, 1, 2)
```

In contract? (IN / OUT / UNSURE):

## Item 35

```python
def prime_length(string):
    """Write a function that takes a string and returns True if the string
    length is a prime number or False otherwise
    """
```

```python
assert prime_length('Hello') == True
assert prime_length('abcdcba') == True
assert prime_length('kittens') == True
assert prime_length('orange') == False
```

Call:

```python
prime_length('kk')
```

In contract? (IN / OUT / UNSURE):

## Item 36

Write a function to check whether a given string has a capital letter, a lower case letter, a number and specified length using lambda function.

```python
assert check_string('python')==['String must have 1 upper case character.', 'String must have 1 number.', 'String length should be atleast 8.']
assert check_string('123python')==['String must have 1 upper case character.']
assert check_string('123Python')==['Valid string.']
```

Call:

```python
check_string('NJXyyvl')
```

In contract? (IN / OUT / UNSURE):

## Item 37

Write a function to find the maximum sum in the given right triangle of numbers.

```python
assert max_sum([[1], [2,1], [3,3,2]], 3) == 6
assert max_sum([[1], [1, 2], [4, 1, 12]], 3) == 15 
assert max_sum([[2], [3,2], [13,23,12]], 3) == 28
```

Call:

```python
max_sum([[4, 1, 12], [4, 1, 12], [4, 1, 12]], 3)
```

In contract? (IN / OUT / UNSURE):

## Item 38

Write a function to display sign of the chinese zodiac for given year.

```python
assert chinese_zodiac(1997)==('Ox')
assert chinese_zodiac(1998)==('Tiger')
assert chinese_zodiac(1994)==('Dog')
```

Call:

```python
chinese_zodiac(921)
```

In contract? (IN / OUT / UNSURE):

## Item 39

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
valid_date('08-0420600')
```

In contract? (IN / OUT / UNSURE):

## Item 40

```python
def is_nested(string):
    '''
    Create a function that takes a string as input which contains only square brackets.
    The function should return True if and only if there is a valid subsequence of brackets 
    where at least one bracket in the subsequence is nested.
    '''
```

```python
assert is_nested('[[]]') == True
assert is_nested('[]]]]]]][[[[[]') == False
assert is_nested('[][]') == False
assert is_nested('[]') == False
assert is_nested('[[][]]') == True
assert is_nested('[[]][[') == True
```

Call:

```python
is_nested('[][]][[')
```

In contract? (IN / OUT / UNSURE):

## Item 41

Write a python function to find the length of the last word in a given string.

```python
assert length_Of_Last_Word("python language") == 8
assert length_Of_Last_Word("PHP") == 3
assert length_Of_Last_Word("") == 0
```

Call:

```python
length_Of_Last_Word(' lwnguage')
```

In contract? (IN / OUT / UNSURE):

## Item 42

Write a function to add two integers. however, if the sum is between the given range it will return 20.

```python
assert sum_nums(2,10,11,20)==20
assert sum_nums(15,17,1,10)==32
assert sum_nums(10,15,5,30)==20
```

Call:

```python
sum_nums(2, 10, 17, 20)
```

In contract? (IN / OUT / UNSURE):

## Item 43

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
numerical_letter_grade([4.0, 3, 1.7, 2, 2.665])
```

In contract? (IN / OUT / UNSURE):

## Item 44

Write a function to find the maximum sum in the given right triangle of numbers.

```python
assert max_sum([[1], [2,1], [3,3,2]], 3) == 6
assert max_sum([[1], [1, 2], [4, 1, 12]], 3) == 15 
assert max_sum([[2], [3,2], [13,23,12]], 3) == 28
```

Call:

```python
max_sum([[1], [2, 3], [3, 3, 2]], 3)
```

In contract? (IN / OUT / UNSURE):

## Item 45

Write a function to add two integers. however, if the sum is between the given range it will return 20.

```python
assert sum_nums(2,10,11,20)==20
assert sum_nums(15,17,1,10)==32
assert sum_nums(10,15,5,30)==20
```

Call:

```python
sum_nums(4, 6, 11, 21)
```

In contract? (IN / OUT / UNSURE):

## Item 46

Write a function to check if the given expression is balanced or not. https://www.geeksforgeeks.org/check-for-balanced-parentheses-in-an-expression/

```python
assert check_expression("{()}[{}]") == True
assert check_expression("{()}[{]") == False
assert check_expression("{()}[{}][]({})") == True
```

Call:

```python
check_expression('{]')
```

In contract? (IN / OUT / UNSURE):

## Item 47

```python
def check_if_last_char_is_a_letter(txt):
    '''
    Create a function that returns True if the last character
    of a given string is an alphabetical character and is not
    a part of a word, and False otherwise.
    Note: "word" is a group of characters separated by space.
    '''
```

```python
assert check_if_last_char_is_a_letter('apple pie') == False
assert check_if_last_char_is_a_letter('apple pi e') == True
assert check_if_last_char_is_a_letter('apple pi e ') == False
assert check_if_last_char_is_a_letter('') == False
```

Call:

```python
check_if_last_char_is_a_letter('apple pi  ')
```

In contract? (IN / OUT / UNSURE):

## Item 48

Write a function to calculate the discriminant value.

```python
assert discriminant_value(4,8,2)==("Two solutions",32)
assert discriminant_value(5,7,9)==("no real solution",-131)
assert discriminant_value(0,0,9)==("one solution",0)
```

Call:

```python
discriminant_value(0, 1, 17)
```

In contract? (IN / OUT / UNSURE):

## Item 49

Write a function to extract the ranges that are missing from the given list with the given start range and end range values.

```python
assert extract_missing([(6, 9), (15, 34), (48, 70)], 2, 100) == [(2, 6), (9, 100), (9, 15), (34, 100), (34, 48), (70, 100)]
assert extract_missing([(7, 2), (15, 19), (38, 50)], 5, 60) == [(5, 7), (2, 60), (2, 15), (19, 60), (19, 38), (50, 60)]
assert extract_missing([(7, 2), (15, 19), (38, 50)], 1, 52) == [(1, 7), (2, 52), (2, 15), (19, 52), (19, 38), (50, 52)]
```

Call:

```python
extract_missing([(7, 2, 7), (15, 19), (38, 50)], 6, 4)
```

In contract? (IN / OUT / UNSURE):

## Item 50

Write a function to extract the ranges that are missing from the given list with the given start range and end range values.

```python
assert extract_missing([(6, 9), (15, 34), (48, 70)], 2, 100) == [(2, 6), (9, 100), (9, 15), (34, 100), (34, 48), (70, 100)]
assert extract_missing([(7, 2), (15, 19), (38, 50)], 5, 60) == [(5, 7), (2, 60), (2, 15), (19, 60), (19, 38), (50, 60)]
assert extract_missing([(7, 2), (15, 19), (38, 50)], 1, 52) == [(1, 7), (2, 52), (2, 15), (19, 52), (19, 38), (50, 52)]
```

Call:

```python
extract_missing([(7, 2), (15, 19), (38, 50)], 6, 4)
```

In contract? (IN / OUT / UNSURE):

## Item 51

Write a function to search an element in the given array by using binary search.

```python
assert binary_search([1,2,3,5,8], 6) == False
assert binary_search([7, 8, 9, 10, 13], 10) == True
assert binary_search([11, 13, 14, 19, 22, 36], 23) == False
```

Call:

```python
binary_search([1, 2, 2, 4, 7, 8, 25], 2)
```

In contract? (IN / OUT / UNSURE):

## Item 52

Write a python function to check whether the given string is a binary string or not.

```python
assert check("01010101010") == "Yes"
assert check("name0") == "No"
assert check("101") == "Yes"
```

Call:

```python
check('1')
```

In contract? (IN / OUT / UNSURE):

## Item 53

Write a python function to minimize the length of the string by removing occurrence of only one character.

```python
assert minimum_Length("mnm") == 1
assert minimum_Length("abcda") == 3
assert minimum_Length("abcb") == 2
```

Call:

```python
minimum_Length('mzz')
```

In contract? (IN / OUT / UNSURE):

## Item 54

Write a function to re-arrange the given array in alternating positive and negative items.

```python
assert re_arrange([-5, -2, 5, 2, 4,	7, 1, 8, 0, -8], 10) == [-5, 5, -2, 2, -8, 4, 7, 1, 8, 0]
assert re_arrange([1, 2, 3, -4, -1, 4], 6) == [-4, 1, -1, 2, 3, 4]
assert re_arrange([4, 7, 9, 77, -4, 5, -3, -9], 8) == [-4, 4, -3, 7, -9, 9, 77, 5]
```

Call:

```python
re_arrange([-8, -5, 4, 7, -2, -8, 0, 7, 1, 2], 10)
```

In contract? (IN / OUT / UNSURE):

## Item 55

Write a function to find if the given number is abundant or not.

```python
assert check_abundant(12) == True
assert check_abundant(15) == False
assert check_abundant(18) == True
```

Call:

```python
check_abundant(28)
```

In contract? (IN / OUT / UNSURE):

## Item 56

Write a python function to find the minimum element in a sorted and rotated array.

```python
assert find_Min([1,2,3,4,5],0,4) == 1
assert find_Min([4,6,8],0,2) == 4
assert find_Min([2,3,5,7,9],0,4) == 2
```

Call:

```python
find_Min([1, 1, 2, 4, 5], 0, 1)
```

In contract? (IN / OUT / UNSURE):

## Item 57

Write a function to re-arrange the given array in alternating positive and negative items.

```python
assert re_arrange([-5, -2, 5, 2, 4,	7, 1, 8, 0, -8], 10) == [-5, 5, -2, 2, -8, 4, 7, 1, 8, 0]
assert re_arrange([1, 2, 3, -4, -1, 4], 6) == [-4, 1, -1, 2, 3, 4]
assert re_arrange([4, 7, 9, 77, -4, 5, -3, -9], 8) == [-4, 4, -3, 7, -9, 9, 77, 5]
```

Call:

```python
re_arrange([-1, 2, 3, -4, -1, 4], 8)
```

In contract? (IN / OUT / UNSURE):

## Item 58

The input is given as - a dictionary with a student name as a key and a tuple of float (student_height, student_weight) as a value, - minimal height, - minimal weight. Write a function to filter students that have height and weight above the minimum.

```python
assert filter_data({'Cierra Vega': (6.2, 70), 'Alden Cantrell': (5.9, 65), 'Kierra Gentry': (6.0, 68), 'Pierre Cox': (5.8, 66)},6.0,70)=={'Cierra Vega': (6.2, 70)}
assert filter_data({'Cierra Vega': (6.2, 70), 'Alden Cantrell': (5.9, 65), 'Kierra Gentry': (6.0, 68), 'Pierre Cox': (5.8, 66)},5.9,67)=={'Cierra Vega': (6.2, 70),'Kierra Gentry': (6.0, 68)}
assert filter_data({'Cierra Vega': (6.2, 70), 'Alden Cantrell': (5.9, 65), 'Kierra Gentry': (6.0, 68), 'Pierre Cox': (5.8, 66)},5.7,64)=={'Cierra Vega': (6.2, 70),'Alden Cantrell': (5.9, 65),'Kierra Gentry': (6.0, 68),'Pierre Cox': (5.8, 66)}
```

Call:

```python
filter_data({'Cierra Vega': (6.2, 70), 'Alden Cantrell': (5.9, 65), 'Pierre Cox': (5.8, 66), 'Cierr Vega': (6.9, 65)}, 2.95, 66)
```

In contract? (IN / OUT / UNSURE):

## Item 59

Write a python function to check whether the hexadecimal number is even or odd.

```python
assert even_or_odd("AB3454D") =="Odd"
assert even_or_odd("ABC") == "Even"
assert even_or_odd("AAD") == "Odd"
```

Call:

```python
even_or_odd('EAE')
```

In contract? (IN / OUT / UNSURE):

## Item 60

Write a function to check for the number of jumps required of given length to reach a point of form (d, 0) from origin in a 2d plane.

```python
assert min_Jumps(3,4,11)==3.5
assert min_Jumps(3,4,0)==0
assert min_Jumps(11,14,11)==1
```

Call:

```python
min_Jumps(1, 4, 3)
```

In contract? (IN / OUT / UNSURE):
