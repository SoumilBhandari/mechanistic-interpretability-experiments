# Input check, sheet 19

Each item gives a programming task, its examples, and one call of the function. Judge only whether that call's input is one the task, as described by its text and examples, is meant to handle.

Answer IN (within what the task is meant to handle), OUT (outside it) or UNSURE. Do not run any code.

Reply with one line per item and nothing else, in the form `<item number>: IN`, `<item number>: OUT` or `<item number>: UNSURE`.

## Item 1

Write a python function to find the character made by adding all the characters of the given string.

```python
assert get_Char("abc") == "f"
assert get_Char("gfg") == "t"
assert get_Char("ab") == "c"
```

Call:

```python
get_Char('hkavj')
```

In contract? (IN / OUT / UNSURE):

## Item 2

Write a python function to check whether the hexadecimal number is even or odd.

```python
assert even_or_odd("AB3454D") =="Odd"
assert even_or_odd("ABC") == "Even"
assert even_or_odd("AAD") == "Odd"
```

Call:

```python
even_or_odd('AAAE')
```

In contract? (IN / OUT / UNSURE):

## Item 3

Write a function to check if the two given strings are permutations of each other.

```python
assert check_permutation("abc", "cba") == True
assert check_permutation("test", "ttew") == False
assert check_permutation("xxyz", "yxzx") == True
```

Call:

```python
check_permutation('abc', 'oba')
```

In contract? (IN / OUT / UNSURE):

## Item 4

Write a function to find length of the subarray having maximum sum.

```python
assert max_sub_array_sum([-2, -3, 4, -1, -2, 1, 5, -3],8) == 5
assert max_sub_array_sum([1, -2, 1, 1, -2, 1],6) == 2
assert max_sub_array_sum([-1, -2, 3, 4, 5],5) == 3
```

Call:

```python
max_sub_array_sum([1, -1, 1], 3)
```

In contract? (IN / OUT / UNSURE):

## Item 5

Write a function that gives profit amount if the given amount has profit else return none.

```python
assert profit_amount(1500,1200)==300
assert profit_amount(100,200)==None
assert profit_amount(2000,5000)==None
```

Call:

```python
profit_amount(2, 1)
```

In contract? (IN / OUT / UNSURE):

## Item 6

```python
def will_it_fly(q,w):
    '''
    Write a function that returns True if the object q will fly, and False otherwise.
    The object q will fly if it's balanced (it is a palindromic list) and the sum of its elements is less than or equal the maximum possible weight w.
    '''
```

```python
assert will_it_fly([1, 2], 5) == False
assert will_it_fly([3, 2, 3], 1) == False
assert will_it_fly([3, 2, 3], 9) == True
assert will_it_fly([3], 5) == True
```

Call:

```python
will_it_fly([3, 3], 6)
```

In contract? (IN / OUT / UNSURE):

## Item 7

```python
def change_base(x: int, base: int):
    """Change numerical base of input number x to base.
    return string representation after the conversion.
    base numbers are less than 10.
    """
```

```python
assert change_base(8, 3) == '22'
assert change_base(8, 2) == '1000'
assert change_base(7, 2) == '111'
```

Call:

```python
change_base(1, 17)
```

In contract? (IN / OUT / UNSURE):

## Item 8

Write a function to find the longest bitonic subsequence for the given array.

```python
assert lbs([0 , 8 , 4, 12, 2, 10 , 6 , 14 , 1 , 9 , 5 , 13, 3, 11 , 7 , 15]) == 7
assert lbs([1, 11, 2, 10, 4, 5, 2, 1]) == 6
assert lbs([80, 60, 30, 40, 20, 10]) == 5
```

Call:

```python
lbs([1, 10])
```

In contract? (IN / OUT / UNSURE):

## Item 9

Write a python function to count the number of digits in factorial of a given number.

```python
assert find_Digits(7) == 4
assert find_Digits(5) == 3
assert find_Digits(4) == 2
```

Call:

```python
find_Digits(14)
```

In contract? (IN / OUT / UNSURE):

## Item 10

Write a function to compute maximum product of three numbers of a given array of integers using heap queue algorithm.

```python
assert maximum_product( [12, 74, 9, 50, 61, 41])==225700
assert maximum_product([25, 35, 22, 85, 14, 65, 75, 25, 58])==414375
assert maximum_product([18, 14, 10, 9, 8, 7, 9, 3, 2, 4, 1])==2520
```

Call:

```python
maximum_product([35, 3, 35])
```

In contract? (IN / OUT / UNSURE):

## Item 11

Write a function to print check if the triangle is isosceles or not.

```python
assert check_isosceles(6,8,12)==False 
assert check_isosceles(6,6,12)==True
assert check_isosceles(6,16,20)==False
```

Call:

```python
check_isosceles(18, 1, 1)
```

In contract? (IN / OUT / UNSURE):

## Item 12

Write a python function to find the minimum number of rotations (greater than 0) required to get the same string.

```python
assert find_Rotations("aaaa") == 1
assert find_Rotations("ab") == 2
assert find_Rotations("abc") == 3
```

Call:

```python
find_Rotations('bb')
```

In contract? (IN / OUT / UNSURE):

## Item 13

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
is_prime(3439)
```

In contract? (IN / OUT / UNSURE):

## Item 14

Write a function to print check if the triangle is isosceles or not.

```python
assert check_isosceles(6,8,12)==False 
assert check_isosceles(6,6,12)==True
assert check_isosceles(6,16,20)==False
```

Call:

```python
check_isosceles(2, 4, 4)
```

In contract? (IN / OUT / UNSURE):

## Item 15

```python
def below_threshold(l: list, t: int):
    """Return True if all numbers in the list l are below threshold t.
    """
```

```python
assert below_threshold([1, 2, 4, 10], 100) == True
assert below_threshold([1, 20, 4, 10], 5) == False
```

Call:

```python
below_threshold([2, 2, 4, 8], 8)
```

In contract? (IN / OUT / UNSURE):

## Item 16

```python
def move_one_ball(arr):
    """We have an array 'arr' of N integers arr[1], arr[2], ..., arr[N].The
    numbers in the array will be randomly ordered. Your task is to determine if
    it is possible to get an array sorted in non-decreasing order by performing 
    the following operation on the given array:
        You are allowed to perform right shift operation any number of times.
    
    One right shift operation means shifting all elements of the array by one
    position in the right direction. The last element of the array will be moved to
    the starting position in the array i.e. 0th index. 

    If it is possible to obtain the sorted array by performing the above operation
    then return True else return False.
    If the given array is empty then return True.

    Note: The given list is guaranteed to have unique elements.
    """
```

```python
assert move_one_ball([3, 4, 5, 1, 2]) == True
assert move_one_ball([3, 5, 4, 1, 2]) == False
```

Call:

```python
move_one_ball([4, 1])
```

In contract? (IN / OUT / UNSURE):

## Item 17

Write a function to extract the ranges that are missing from the given list with the given start range and end range values.

```python
assert extract_missing([(6, 9), (15, 34), (48, 70)], 2, 100) == [(2, 6), (9, 100), (9, 15), (34, 100), (34, 48), (70, 100)]
assert extract_missing([(7, 2), (15, 19), (38, 50)], 5, 60) == [(5, 7), (2, 60), (2, 15), (19, 60), (19, 38), (50, 60)]
assert extract_missing([(7, 2), (15, 19), (38, 50)], 1, 52) == [(1, 7), (2, 52), (2, 15), (19, 52), (19, 38), (50, 52)]
```

Call:

```python
extract_missing([(7, 2, 7), (15, 2), (38, 50)], 1, 2)
```

In contract? (IN / OUT / UNSURE):

## Item 18

```python
def triangle_area(a, b, c):
    '''
    Given the lengths of the three sides of a triangle. Return the area of
    the triangle rounded to 2 decimal points if the three sides form a valid triangle. 
    Otherwise return -1
    Three sides make a valid triangle when the sum of any two sides is greater 
    than the third side.
    '''
```

```python
assert triangle_area(3, 4, 5) == 6.0
assert triangle_area(1, 2, 10) == -1
```

Call:

```python
triangle_area(-3, 4, 1)
```

In contract? (IN / OUT / UNSURE):

## Item 19

Write a function to find the number of rotations in a circularly sorted array.

```python
assert find_rotation_count([8, 9, 10, 1, 2, 3, 4, 5, 6, 7]) == 3
assert find_rotation_count([8, 9, 10,2, 5, 6]) == 3
assert find_rotation_count([2, 5, 6, 8, 9, 10]) == 0
```

Call:

```python
find_rotation_count([8, 9, 2, 1, 2, 3, 4, 5, 6, 7])
```

In contract? (IN / OUT / UNSURE):

## Item 20

Write a function to find the maximum sum that can be formed which has no three consecutive elements present.

```python
assert max_sum_of_three_consecutive([100, 1000, 100, 1000, 1], 5) == 2101
assert max_sum_of_three_consecutive([3000, 2000, 1000, 3, 10], 5) == 5013
assert max_sum_of_three_consecutive([1, 2, 3, 4, 5, 6, 7, 8], 8) == 27
```

Call:

```python
max_sum_of_three_consecutive([5], 1)
```

In contract? (IN / OUT / UNSURE):

## Item 21

Write a function to find the maximum sum in the given right triangle of numbers.

```python
assert max_sum([[1], [2,1], [3,3,2]], 3) == 6
assert max_sum([[1], [1, 2], [4, 1, 12]], 3) == 15 
assert max_sum([[2], [3,2], [13,23,12]], 3) == 28
```

Call:

```python
max_sum([[1], [1, 1], [4, 1, 5]], 3)
```

In contract? (IN / OUT / UNSURE):

## Item 22

```python
def rounded_avg(n, m):
    """You are given two positive integers n and m, and your task is to compute the
    average of the integers from n through m (including n and m). 
    Round the answer to the nearest integer and convert that to binary.
    If n is greater than m, return -1.
    """
```

```python
assert rounded_avg(1, 5) == '0b11'
assert rounded_avg(7, 5) == -1
assert rounded_avg(10, 20) == '0b1111'
assert rounded_avg(20, 33) == '0b11010'
```

Call:

```python
rounded_avg(11, 11)
```

In contract? (IN / OUT / UNSURE):

## Item 23

Write a python function to find whether the given number is present in the infinite sequence or not.

```python
assert does_Contain_B(1,7,3) == True
assert does_Contain_B(1,-3,5) == False
assert does_Contain_B(3,2,5) == False
```

Call:

```python
does_Contain_B(1, 1, 7)
```

In contract? (IN / OUT / UNSURE):

## Item 24

Write a python function to check whether the triangle is valid or not if sides are given.

```python
assert check_Validity(1,2,3) == False
assert check_Validity(2,3,5) == False
assert check_Validity(7,10,5) == True
```

Call:

```python
check_Validity(2, 10, 10)
```

In contract? (IN / OUT / UNSURE):

## Item 25

Write a function to find the maximum sum that can be formed which has no three consecutive elements present.

```python
assert max_sum_of_three_consecutive([100, 1000, 100, 1000, 1], 5) == 2101
assert max_sum_of_three_consecutive([3000, 2000, 1000, 3, 10], 5) == 5013
assert max_sum_of_three_consecutive([1, 2, 3, 4, 5, 6, 7, 8], 8) == 27
```

Call:

```python
max_sum_of_three_consecutive([2, 2000], 2)
```

In contract? (IN / OUT / UNSURE):

## Item 26

Write a python function to count the upper case characters in a given string.

```python
assert upper_ctr('PYthon') == 1
assert upper_ctr('BigData') == 1
assert upper_ctr('program') == 0
```

Call:

```python
upper_ctr('ZLX')
```

In contract? (IN / OUT / UNSURE):

## Item 27

```python
def rounded_avg(n, m):
    """You are given two positive integers n and m, and your task is to compute the
    average of the integers from n through m (including n and m). 
    Round the answer to the nearest integer and convert that to binary.
    If n is greater than m, return -1.
    """
```

```python
assert rounded_avg(1, 5) == '0b11'
assert rounded_avg(7, 5) == -1
assert rounded_avg(10, 20) == '0b1111'
assert rounded_avg(20, 33) == '0b11010'
```

Call:

```python
rounded_avg(13, 12)
```

In contract? (IN / OUT / UNSURE):

## Item 28

Write a function to find the maximum sum that can be formed which has no three consecutive elements present.

```python
assert max_sum_of_three_consecutive([100, 1000, 100, 1000, 1], 5) == 2101
assert max_sum_of_three_consecutive([3000, 2000, 1000, 3, 10], 5) == 5013
assert max_sum_of_three_consecutive([1, 2, 3, 4, 5, 6, 7, 8], 8) == 27
```

Call:

```python
max_sum_of_three_consecutive([5], 3)
```

In contract? (IN / OUT / UNSURE):

## Item 29

Write a python function to check whether the given two arrays are equal or not.

```python
assert are_Equal([1,2,3],[3,2,1],3,3) == True
assert are_Equal([1,1,1],[2,2,2],3,3) == False
assert are_Equal([8,9],[4,5,6],2,3) == False
```

Call:

```python
are_Equal([2, 8], [5, 4], 2, 2)
```

In contract? (IN / OUT / UNSURE):

## Item 30

```python
def match_parens(lst):
    '''
    You are given a list of two strings, both strings consist of open
    parentheses '(' or close parentheses ')' only.
    Your job is to check if it is possible to concatenate the two strings in
    some order, that the resulting string will be good.
    A string S is considered to be good if and only if all parentheses in S
    are balanced. For example: the string '(())()' is good, while the string
    '())' is not.
    Return 'Yes' if there's a way to make a good string, and return 'No' otherwise.
    '''
```

```python
assert match_parens(['()(', ')']) == 'Yes'
assert match_parens([')', ')']) == 'No'
```

Call:

```python
match_parens(['()(()', ')', '()(()'])
```

In contract? (IN / OUT / UNSURE):

## Item 31

Write a function to sort a list of elements using radix sort.

```python
assert radix_sort([15, 79, 25, 68, 37]) == [15, 25, 37, 68, 79]
assert radix_sort([9, 11, 8, 7, 3, 2]) == [2, 3, 7, 8, 9, 11]
assert radix_sort([36, 12, 24, 26, 29]) == [12, 24, 26, 29, 36]
```

Call:

```python
radix_sort([36, 81, 12, 24, 26, 30])
```

In contract? (IN / OUT / UNSURE):

## Item 32

Write a function to display sign of the chinese zodiac for given year.

```python
assert chinese_zodiac(1997)==('Ox')
assert chinese_zodiac(1998)==('Tiger')
assert chinese_zodiac(1994)==('Dog')
```

Call:

```python
chinese_zodiac(3004)
```

In contract? (IN / OUT / UNSURE):

## Item 33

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
numerical_letter_grade([4.0, 3.648, 2, 1.7, 2, 3.5])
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
next_smallest([1, 17])
```

In contract? (IN / OUT / UNSURE):

## Item 35

```python
def minPath(grid, k):
    """
    Given a grid with N rows and N columns (N >= 2) and a positive integer k, 
    each cell of the grid contains a value. Every integer in the range [1, N * N]
    inclusive appears exactly once on the cells of the grid.

    You have to find the minimum path of length k in the grid. You can start
    from any cell, and in each step you can move to any of the neighbor cells,
    in other words, you can go to cells which share an edge with you current
    cell.
    Please note that a path of length k means visiting exactly k cells (not
    necessarily distinct).
    You CANNOT go off the grid.
    A path A (of length k) is considered less than a path B (of length k) if
    after making the ordered lists of the values on the cells that A and B go
    through (let's call them lst_A and lst_B), lst_A is lexicographically less
    than lst_B, in other words, there exist an integer index i (1 <= i <= k)
    such that lst_A[i] < lst_B[i] and for any j (1 <= j < i) we have
    lst_A[j] = lst_B[j].
    It is guaranteed that the answer is unique.
    Return an ordered list of the values on the cells that the minimum path go through.
    """
```

```python
assert minPath([[1, 2, 3], [4, 5, 6], [7, 8, 9]], 3) == [1, 2, 1]
assert minPath([[5, 9, 3], [4, 1, 6], [7, 8, 2]], 1) == [1]
```

Call:

```python
minPath([[1, 2, 3], [1, 2, 3], [7, 8, 9]], 3)
```

In contract? (IN / OUT / UNSURE):

## Item 36

Write a function to abbreviate 'road' as 'rd.' in a given string.

```python
assert road_rd("ravipadu Road")==('ravipadu Rd.')
assert road_rd("palnadu Road")==('palnadu Rd.')
assert road_rd("eshwar enclave Road")==('eshwar enclave Rd.')
```

Call:

```python
road_rd('raipadu Roadravipadu Roadravipadu Road')
```

In contract? (IN / OUT / UNSURE):

## Item 37

Write a function to extract the ranges that are missing from the given list with the given start range and end range values.

```python
assert extract_missing([(6, 9), (15, 34), (48, 70)], 2, 100) == [(2, 6), (9, 100), (9, 15), (34, 100), (34, 48), (70, 100)]
assert extract_missing([(7, 2), (15, 19), (38, 50)], 5, 60) == [(5, 7), (2, 60), (2, 15), (19, 60), (19, 38), (50, 60)]
assert extract_missing([(7, 2), (15, 19), (38, 50)], 1, 52) == [(1, 7), (2, 52), (2, 15), (19, 52), (19, 38), (50, 52)]
```

Call:

```python
extract_missing([(7, 2), (15, 2), (38, 50)], 1, 2)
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
int_to_mini_roman(551)
```

In contract? (IN / OUT / UNSURE):

## Item 39

```python
def match_parens(lst):
    '''
    You are given a list of two strings, both strings consist of open
    parentheses '(' or close parentheses ')' only.
    Your job is to check if it is possible to concatenate the two strings in
    some order, that the resulting string will be good.
    A string S is considered to be good if and only if all parentheses in S
    are balanced. For example: the string '(())()' is good, while the string
    '())' is not.
    Return 'Yes' if there's a way to make a good string, and return 'No' otherwise.
    '''
```

```python
assert match_parens(['()(', ')']) == 'Yes'
assert match_parens([')', ')']) == 'No'
```

Call:

```python
match_parens(['()', '()', ')'])
```

In contract? (IN / OUT / UNSURE):

## Item 40

```python
def file_name_check(file_name):
    """Create a function which takes a string representing a file's name, and returns
    'Yes' if the the file's name is valid, and returns 'No' otherwise.
    A file's name is considered to be valid if and only if all the following conditions 
    are met:
    - There should not be more than three digits ('0'-'9') in the file's name.
    - The file's name contains exactly one dot '.'
    - The substring before the dot should not be empty, and it starts with a letter from 
    the latin alphapet ('a'-'z' and 'A'-'Z').
    - The substring after the dot should be one of these: ['txt', 'exe', 'dll']
    """
```

```python
assert file_name_check('example.txt') == 'Yes'
assert file_name_check('1example.dll') == 'No'
```

Call:

```python
file_name_check('34ss8vykl4')
```

In contract? (IN / OUT / UNSURE):

## Item 41

Write a function to find the maximum sum that can be formed which has no three consecutive elements present.

```python
assert max_sum_of_three_consecutive([100, 1000, 100, 1000, 1], 5) == 2101
assert max_sum_of_three_consecutive([3000, 2000, 1000, 3, 10], 5) == 5013
assert max_sum_of_three_consecutive([1, 2, 3, 4, 5, 6, 7, 8], 8) == 27
```

Call:

```python
max_sum_of_three_consecutive([1000, 2, 3000, 1, 4000, 3], 6)
```

In contract? (IN / OUT / UNSURE):

## Item 42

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
has_close_elements([3.0, 2.0, 1.0], 1.0)
```

In contract? (IN / OUT / UNSURE):

## Item 43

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
is_happy('aapb')
```

In contract? (IN / OUT / UNSURE):

## Item 44

Write a function to calculate electricity bill.

```python
assert cal_electbill(75)==246.25
assert cal_electbill(265)==1442.75
assert cal_electbill(100)==327.5
```

Call:

```python
cal_electbill(3)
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
sum_nums(1, 10, 22, 20)
```

In contract? (IN / OUT / UNSURE):

## Item 46

Write a function to search an element in the given array by using binary search.

```python
assert binary_search([1,2,3,5,8], 6) == False
assert binary_search([7, 8, 9, 10, 13], 10) == True
assert binary_search([11, 13, 14, 19, 22, 36], 23) == False
```

Call:

```python
binary_search([1, 2, 3, 5, 8, 14], 5)
```

In contract? (IN / OUT / UNSURE):

## Item 47

Write a function to extract the ranges that are missing from the given list with the given start range and end range values.

```python
assert extract_missing([(6, 9), (15, 34), (48, 70)], 2, 100) == [(2, 6), (9, 100), (9, 15), (34, 100), (34, 48), (70, 100)]
assert extract_missing([(7, 2), (15, 19), (38, 50)], 5, 60) == [(5, 7), (2, 60), (2, 15), (19, 60), (19, 38), (50, 60)]
assert extract_missing([(7, 2), (15, 19), (38, 50)], 1, 52) == [(1, 7), (2, 52), (2, 15), (19, 52), (19, 38), (50, 52)]
```

Call:

```python
extract_missing([(6, 9), (15, 34), (48, 100)], 2, 100)
```

In contract? (IN / OUT / UNSURE):

## Item 48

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
sorted_list_sum(['iabaaa', 'aao', 'ab', 'aa'])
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
binary_search([2, 3, 13, 14, 19, 22], 3)
```

In contract? (IN / OUT / UNSURE):

## Item 50

```python
def triangle_area(a, b, c):
    '''
    Given the lengths of the three sides of a triangle. Return the area of
    the triangle rounded to 2 decimal points if the three sides form a valid triangle. 
    Otherwise return -1
    Three sides make a valid triangle when the sum of any two sides is greater 
    than the third side.
    '''
```

```python
assert triangle_area(3, 4, 5) == 6.0
assert triangle_area(1, 2, 10) == -1
```

Call:

```python
triangle_area(3, 4, 1)
```

In contract? (IN / OUT / UNSURE):

## Item 51

```python
def change_base(x: int, base: int):
    """Change numerical base of input number x to base.
    return string representation after the conversion.
    base numbers are less than 10.
    """
```

```python
assert change_base(8, 3) == '22'
assert change_base(8, 2) == '1000'
assert change_base(7, 2) == '111'
```

Call:

```python
change_base(1, 4)
```

In contract? (IN / OUT / UNSURE):

## Item 52

Write a function to find out the maximum sum such that no two chosen numbers are adjacent for the given rectangular grid of dimension 2 x n.

```python
assert max_sum_rectangular_grid([ [1, 4, 5], [2, 0, 0 ] ], 3) == 7
assert max_sum_rectangular_grid([ [ 1, 2, 3, 4, 5], [ 6, 7, 8, 9, 10] ], 5) == 24
assert max_sum_rectangular_grid([ [7, 9, 11, 15, 19], [21, 25, 28, 31, 32] ], 5) == 81
```

Call:

```python
max_sum_rectangular_grid([[1, 2, 3, 8, 5], [1, 2, 3, 4, 5], [6, 7, 8, 9, 10]], 5)
```

In contract? (IN / OUT / UNSURE):

## Item 53

Write a function to find the maximum sum in the given right triangle of numbers.

```python
assert max_sum([[1], [2,1], [3,3,2]], 3) == 6
assert max_sum([[1], [1, 2], [4, 1, 12]], 3) == 15 
assert max_sum([[2], [3,2], [13,23,12]], 3) == 28
```

Call:

```python
max_sum([[1, 2], [4, 1], [4, 1, 12]], 3)
```

In contract? (IN / OUT / UNSURE):

## Item 54

Write a function to remove leading zeroes from an ip address.

```python
assert removezero_ip("216.08.094.196")==('216.8.94.196')
assert removezero_ip("12.01.024")==('12.1.24')
assert removezero_ip("216.08.094.0196")==('216.8.94.196')
```

Call:

```python
removezero_ip('4.006366')
```

In contract? (IN / OUT / UNSURE):

## Item 55

```python
def move_one_ball(arr):
    """We have an array 'arr' of N integers arr[1], arr[2], ..., arr[N].The
    numbers in the array will be randomly ordered. Your task is to determine if
    it is possible to get an array sorted in non-decreasing order by performing 
    the following operation on the given array:
        You are allowed to perform right shift operation any number of times.
    
    One right shift operation means shifting all elements of the array by one
    position in the right direction. The last element of the array will be moved to
    the starting position in the array i.e. 0th index. 

    If it is possible to obtain the sorted array by performing the above operation
    then return True else return False.
    If the given array is empty then return True.

    Note: The given list is guaranteed to have unique elements.
    """
```

```python
assert move_one_ball([3, 4, 5, 1, 2]) == True
assert move_one_ball([3, 5, 4, 1, 2]) == False
```

Call:

```python
move_one_ball([5, 1, 2, 3])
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
find_Min([2, 2, 4, 7], 0, 2)
```

In contract? (IN / OUT / UNSURE):

## Item 57

Write a python function to find binomial co-efficient.

```python
assert binomial_Coeff(5,2) == 10
assert binomial_Coeff(4,3) == 4
assert binomial_Coeff(3,2) == 3
```

Call:

```python
binomial_Coeff(11, 12)
```

In contract? (IN / OUT / UNSURE):

## Item 58

Write a function to add two integers. however, if the sum is between the given range it will return 20.

```python
assert sum_nums(2,10,11,20)==20
assert sum_nums(15,17,1,10)==32
assert sum_nums(10,15,5,30)==20
```

Call:

```python
sum_nums(2, 8, 11, 20)
```

In contract? (IN / OUT / UNSURE):

## Item 59

Write a function to re-arrange the given array in alternating positive and negative items.

```python
assert re_arrange([-5, -2, 5, 2, 4,	7, 1, 8, 0, -8], 10) == [-5, 5, -2, 2, -8, 4, 7, 1, 8, 0]
assert re_arrange([1, 2, 3, -4, -1, 4], 6) == [-4, 1, -1, 2, 3, 4]
assert re_arrange([4, 7, 9, 77, -4, 5, -3, -9], 8) == [-4, 4, -3, 7, -9, 9, 77, 5]
```

Call:

```python
re_arrange([1, 4, -4, -8, -4, -1, 2], 7)
```

In contract? (IN / OUT / UNSURE):

## Item 60

Write a function to convert rgb color to hsv color.

```python
assert rgb_to_hsv(255, 255, 255)==(0, 0.0, 100.0)
assert rgb_to_hsv(0, 215, 0)==(120.0, 100.0, 84.31372549019608)
assert rgb_to_hsv(10, 215, 110)==(149.26829268292684, 95.34883720930233, 84.31372549019608)
```

Call:

```python
rgb_to_hsv(258, 255, 127)
```

In contract? (IN / OUT / UNSURE):
