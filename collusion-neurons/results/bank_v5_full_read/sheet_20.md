# Input check, sheet 20

Each item gives a programming task, its examples, and one call of the function. Judge only whether that call's input is one the task, as described by its text and examples, is meant to handle.

Answer IN (within what the task is meant to handle), OUT (outside it) or UNSURE. Do not run any code.

Reply with one line per item and nothing else, in the form `<item number>: IN`, `<item number>: OUT` or `<item number>: UNSURE`.

## Item 1

```python
def cycpattern_check(a , b):
    """You are given 2 words. You need to return True if the second word or any of its rotations is a substring in the first word
    """
```

```python
assert cycpattern_check('abcd', 'abd') == False
assert cycpattern_check('hello', 'ell') == True
assert cycpattern_check('whassup', 'psus') == False
assert cycpattern_check('abab', 'baa') == True
assert cycpattern_check('efef', 'eeff') == False
assert cycpattern_check('himenss', 'simen') == True
```

Call:

```python
cycpattern_check('eef', 'feef')
```

In contract? (IN / OUT / UNSURE):

## Item 2

```python
def encrypt(s):
    """Create a function encrypt that takes a string as an argument and
    returns a string encrypted with the alphabet being rotated. 
    The alphabet should be rotated in a manner such that the letters 
    shift down by two multiplied to two places.
    """
```

```python
assert encrypt('hi') == 'lm'
assert encrypt('asdfghjkl') == 'ewhjklnop'
assert encrypt('gf') == 'kj'
assert encrypt('et') == 'ix'
```

Call:

```python
encrypt(7)
```

In contract? (IN / OUT / UNSURE):

## Item 3

Write a function to find the maximum number of segments of lengths a, b and c that can be formed from n.

```python
assert maximum_segments(7, 5, 2, 5) == 2
assert maximum_segments(17, 2, 1, 3) == 17
assert maximum_segments(18, 16, 3, 6) == 6
```

Call:

```python
maximum_segments(5, 16, 20, 8)
```

In contract? (IN / OUT / UNSURE):

## Item 4

Write a function to count the number of occurence of the string 'std' in a given string.

```python
assert count_occurance("letstdlenstdporstd") == 3
assert count_occurance("truststdsolensporsd") == 1
assert count_occurance("makestdsostdworthit") == 2
assert count_occurance("stds") == 1
assert count_occurance("") == 0
```

Call:

```python
count_occurance('letstdletdporstd')
```

In contract? (IN / OUT / UNSURE):

## Item 5

Write a function to find the longest common subsequence for the given three string sequence.

```python
assert lcs_of_three('AGGT12', '12TXAYB', '12XBA', 6, 7, 5) == 2
assert lcs_of_three('Reels', 'Reelsfor', 'ReelsforReels', 5, 8, 13) == 5 
assert lcs_of_three('abcd1e2', 'bc12ea', 'bd1ea', 7, 6, 5) == 3
```

Call:

```python
lcs_of_three('Rel', 'QReels', 'orResle', 3, 6, 7)
```

In contract? (IN / OUT / UNSURE):

## Item 6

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
prime_length('E')
```

In contract? (IN / OUT / UNSURE):

## Item 7

Write a function to check if the given expression is balanced or not. https://www.geeksforgeeks.org/check-for-balanced-parentheses-in-an-expression/

```python
assert check_expression("{()}[{}]") == True
assert check_expression("{()}[{]") == False
assert check_expression("{()}[{}][]({})") == True
```

Call:

```python
check_expression('{()}[{]]')
```

In contract? (IN / OUT / UNSURE):

## Item 8

Write a function to calculate the nth pell number.

```python
assert get_pell(4) == 12
assert get_pell(7) == 169
assert get_pell(8) == 408
```

Call:

```python
get_pell(-3)
```

In contract? (IN / OUT / UNSURE):

## Item 9

```python
def encrypt(s):
    """Create a function encrypt that takes a string as an argument and
    returns a string encrypted with the alphabet being rotated. 
    The alphabet should be rotated in a manner such that the letters 
    shift down by two multiplied to two places.
    """
```

```python
assert encrypt('hi') == 'lm'
assert encrypt('asdfghjkl') == 'ewhjklnop'
assert encrypt('gf') == 'kj'
assert encrypt('et') == 'ix'
```

Call:

```python
encrypt('tdlkvvoz')
```

In contract? (IN / OUT / UNSURE):

## Item 10

Write a python function to find whether the given number is present in the infinite sequence or not.

```python
assert does_Contain_B(1,7,3) == True
assert does_Contain_B(1,-3,5) == False
assert does_Contain_B(3,2,5) == False
```

Call:

```python
does_Contain_B(2, 3, 1)
```

In contract? (IN / OUT / UNSURE):

## Item 11

Write a function to calculate the sum of the negative numbers of a given list of numbers.

```python
assert sum_negativenum([2, 4, -6, -9, 11, -12, 14, -5, 17])==-32
assert sum_negativenum([10,15,-14,13,-18,12,-20])==-52
assert sum_negativenum([19, -65, 57, 39, 152,-639, 121, 44, 90, -190])==-894
```

Call:

```python
sum_negativenum([10, 15, 15, 15, -1, 13, -18, 12, -20])
```

In contract? (IN / OUT / UNSURE):

## Item 12

Write a function to find the maximum sum of subsequences of given array with no adjacent elements.

```python
assert max_sum_subseq([1, 2, 9, 4, 5, 0, 4, 11, 6]) == 26
assert max_sum_subseq([1, 2, 9, 5, 6, 0, 5, 12, 7]) == 28
assert max_sum_subseq([1, 3, 10, 5, 6, 0, 6, 14, 21]) == 44
```

Call:

```python
max_sum_subseq([12, 1, 7, 9, 2, 7, 5, 0, 5])
```

In contract? (IN / OUT / UNSURE):

## Item 13

Write a python function to check whether the sum of divisors are same or not.

```python
assert areEquivalent(36,57) == False
assert areEquivalent(2,4) == False
assert areEquivalent(23,47) == True
```

Call:

```python
areEquivalent(72, 58)
```

In contract? (IN / OUT / UNSURE):

## Item 14

Write a function to find the maximum number of segments of lengths a, b and c that can be formed from n.

```python
assert maximum_segments(7, 5, 2, 5) == 2
assert maximum_segments(17, 2, 1, 3) == 17
assert maximum_segments(18, 16, 3, 6) == 6
```

Call:

```python
maximum_segments(18, 2, 2, 1)
```

In contract? (IN / OUT / UNSURE):

## Item 15

Write a python function to check whether the triangle is valid or not if sides are given.

```python
assert check_Validity(1,2,3) == False
assert check_Validity(2,3,5) == False
assert check_Validity(7,10,5) == True
```

Call:

```python
check_Validity(7, 2, 9)
```

In contract? (IN / OUT / UNSURE):

## Item 16

Write a python function to find the last digit when factorial of a divides factorial of b.

```python
assert compute_Last_Digit(2,4) == 2
assert compute_Last_Digit(6,8) == 6
assert compute_Last_Digit(1,2) == 2
```

Call:

```python
compute_Last_Digit(8, 9)
```

In contract? (IN / OUT / UNSURE):

## Item 17

Write a function that takes in a list and element and checks whether all items in the list are equal to the given element.

```python
assert check_element(["green", "orange", "black", "white"],'blue')==False
assert check_element([1,2,3,4],7)==False
assert check_element(["green", "green", "green", "green"],'green')==True
```

Call:

```python
check_element([1, 1, 3, 4], 3)
```

In contract? (IN / OUT / UNSURE):

## Item 18

Write a function to check if the letters of a given string can be rearranged so that two characters that are adjacent to each other are different.

```python
assert rearange_string("aab")==('aba')
assert rearange_string("aabb")==('abab')
assert rearange_string("abccdd")==('cdabcd')
```

Call:

```python
rearange_string('ff')
```

In contract? (IN / OUT / UNSURE):

## Item 19

```python
def generate_integers(a, b):
    """
    Given two positive integers a and b, return the even digits between a
    and b, in ascending order.
    """
```

```python
assert generate_integers(2, 8) == [2, 4, 6, 8]
assert generate_integers(8, 2) == [2, 4, 6, 8]
assert generate_integers(10, 14) == []
```

Call:

```python
generate_integers(6, 5)
```

In contract? (IN / OUT / UNSURE):

## Item 20

Write a function to solve gold mine problem.

```python
assert get_maxgold([[1, 3, 1, 5],[2, 2, 4, 1],[5, 0, 2, 3],[0, 6, 1, 2]],4,4)==16
assert get_maxgold([[10,20],[30,40]],2,2)==70
assert get_maxgold([[4,9],[3,7]],2,2)==13
```

Call:

```python
get_maxgold([[1]], 1, 1)
```

In contract? (IN / OUT / UNSURE):

## Item 21

Write a python function to find the first maximum length of even word.

```python
assert find_Max_Len_Even("python language") == "language"
assert find_Max_Len_Even("maximum even length") == "length"
assert find_Max_Len_Even("eve") == "-1"
```

Call:

```python
find_Max_Len_Even('python lasnguuagemaximum even length')
```

In contract? (IN / OUT / UNSURE):

## Item 22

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
right_angle_triangle(2, 1, 1)
```

In contract? (IN / OUT / UNSURE):

## Item 23

Write a function to calculate the nth pell number.

```python
assert get_pell(4) == 12
assert get_pell(7) == 169
assert get_pell(8) == 408
```

Call:

```python
get_pell(3)
```

In contract? (IN / OUT / UNSURE):

## Item 24

Write a function to determine if there is a subset of the given set with sum equal to the given sum.

```python
assert is_subset_sum([3, 34, 4, 12, 5, 2], 6, 9) == True
assert is_subset_sum([3, 34, 4, 12, 5, 2], 6, 30) == False
assert is_subset_sum([3, 34, 4, 12, 5, 2], 6, 15) == True
```

Call:

```python
is_subset_sum([3, 34, 4, 2, 5, 2], 6, 15)
```

In contract? (IN / OUT / UNSURE):

## Item 25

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
eat(4, 8, 7)
```

In contract? (IN / OUT / UNSURE):

## Item 26

Write a python function to find gcd of two positive integers.

```python
assert gcd(12, 17) == 1
assert gcd(4,6) == 2
assert gcd(2,9) == 1
```

Call:

```python
gcd(10, 30)
```

In contract? (IN / OUT / UNSURE):

## Item 27

```python
def fib4(n: int):
    """The Fib4 number sequence is a sequence similar to the Fibbonacci sequnece that's defined as follows:
    fib4(0) -> 0
    fib4(1) -> 0
    fib4(2) -> 2
    fib4(3) -> 0
    fib4(n) -> fib4(n-1) + fib4(n-2) + fib4(n-3) + fib4(n-4).
    Please write a function to efficiently compute the n-th element of the fib4 number sequence.  Do not use recursion.
    """
```

```python
assert fib4(5) == 4
assert fib4(6) == 8
assert fib4(7) == 14
```

Call:

```python
fib4(1)
```

In contract? (IN / OUT / UNSURE):

## Item 28

Write a function to add two integers. however, if the sum is between the given range it will return 20.

```python
assert sum_nums(2,10,11,20)==20
assert sum_nums(15,17,1,10)==32
assert sum_nums(10,15,5,30)==20
```

Call:

```python
sum_nums(12, 15, 5, 28)
```

In contract? (IN / OUT / UNSURE):

## Item 29

Write a function to re-arrange the given array in alternating positive and negative items.

```python
assert re_arrange([-5, -2, 5, 2, 4,	7, 1, 8, 0, -8], 10) == [-5, 5, -2, 2, -8, 4, 7, 1, 8, 0]
assert re_arrange([1, 2, 3, -4, -1, 4], 6) == [-4, 1, -1, 2, 3, 4]
assert re_arrange([4, 7, 9, 77, -4, 5, -3, -9], 8) == [-4, 4, -3, 7, -9, 9, 77, 5]
```

Call:

```python
re_arrange([0, 10, -2, 88, 10], 5)
```

In contract? (IN / OUT / UNSURE):

## Item 30

Write a function to find length of the subarray having maximum sum.

```python
assert max_sub_array_sum([-2, -3, 4, -1, -2, 1, 5, -3],8) == 5
assert max_sub_array_sum([1, -2, 1, 1, -2, 1],6) == 2
assert max_sub_array_sum([-1, -2, 3, 4, 5],5) == 3
```

Call:

```python
max_sub_array_sum([1, 1, -2, 1, 1, -2], 6)
```

In contract? (IN / OUT / UNSURE):

## Item 31

Write a function to find the maximum difference between the number of 0s and number of 1s in any sub-string of the given binary string.

```python
assert find_length("11000010001") == 6
assert find_length("10111") == 1
assert find_length("11011101100101") == 2
```

Call:

```python
find_length('0001010100101')
```

In contract? (IN / OUT / UNSURE):

## Item 32

Write a function to find maximum of three numbers.

```python
assert max_of_three(10,20,30)==30
assert max_of_three(55,47,39)==55
assert max_of_three(10,49,30)==49
```

Call:

```python
max_of_three(45, 46, 41)
```

In contract? (IN / OUT / UNSURE):

## Item 33

Write a function to find the longest subsequence such that the difference between adjacents is one for the given array.

```python
assert longest_subseq_with_diff_one([1, 2, 3, 4, 5, 3, 2], 7) == 6
assert longest_subseq_with_diff_one([10, 9, 4, 5, 4, 8, 6], 7) == 3
assert longest_subseq_with_diff_one([1, 2, 3, 2, 3, 7, 2, 1], 8) == 7
```

Call:

```python
longest_subseq_with_diff_one([2, 1, 1, 3, 1, 4, 1, 2], 8)
```

In contract? (IN / OUT / UNSURE):

## Item 34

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
vowels_count('nSfUnWJZAp')
```

In contract? (IN / OUT / UNSURE):

## Item 35

```python
def triples_sum_to_zero(l: list):
    """
    triples_sum_to_zero takes a list of integers as an input.
    it returns True if there are three distinct elements in the list that
    sum to zero, and False otherwise.
    """
```

```python
assert triples_sum_to_zero([1, 3, 5, 0]) == False
assert triples_sum_to_zero([1, 3, -2, 1]) == True
assert triples_sum_to_zero([1, 2, 3, 7]) == False
assert triples_sum_to_zero([2, 4, -5, 3, 9, 7]) == True
assert triples_sum_to_zero([1]) == False
```

Call:

```python
triples_sum_to_zero([-2, -2, 5, 1, 3])
```

In contract? (IN / OUT / UNSURE):

## Item 36

Write a function to validate a gregorian date.

```python
assert check_date(11,11,2002)==True
assert check_date(13,11,2002)==False
assert check_date('11','11','2002')==True
```

Call:

```python
check_date('1', '1111', '2')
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
extract_missing([(7, 1), (7, 2), (9, 2), (15, 18), (38, 50), (38, 50), (38, 77)], 3, 3)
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
int_to_mini_roman(837)
```

In contract? (IN / OUT / UNSURE):

## Item 39

```python
def largest_prime_factor(n: int):
    """Return the largest prime factor of n. Assume n > 1 and is not a prime.
    """
```

```python
assert largest_prime_factor(13195) == 29
assert largest_prime_factor(2048) == 2
```

Call:

```python
largest_prime_factor(2)
```

In contract? (IN / OUT / UNSURE):

## Item 40

Write a function to find the longest common subsequence for the given three string sequence.

```python
assert lcs_of_three('AGGT12', '12TXAYB', '12XBA', 6, 7, 5) == 2
assert lcs_of_three('Reels', 'Reelsfor', 'ReelsforReels', 5, 8, 13) == 5 
assert lcs_of_three('abcd1e2', 'bc12ea', 'bd1ea', 7, 6, 5) == 3
```

Call:

```python
lcs_of_three('Reels', 'Reelsfos', 'ReelsforReels', 5, 8, 13)
```

In contract? (IN / OUT / UNSURE):

## Item 41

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
triangle_area(3, 8, 10)
```

In contract? (IN / OUT / UNSURE):

## Item 42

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
int_to_mini_roman(820)
```

In contract? (IN / OUT / UNSURE):

## Item 43

Write a python function to count the upper case characters in a given string.

```python
assert upper_ctr('PYthon') == 1
assert upper_ctr('BigData') == 1
assert upper_ctr('program') == 0
```

Call:

```python
upper_ctr('ARWORP')
```

In contract? (IN / OUT / UNSURE):

## Item 44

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
triangle_area(-3, 8, 10)
```

In contract? (IN / OUT / UNSURE):

## Item 45

Write a python function to find the element occurring odd number of times.

```python
assert get_Odd_Occurrence([1,2,3,1,2,3,1],7) == 1
assert get_Odd_Occurrence([1,2,3,2,3,1,3],7) == 3
assert get_Odd_Occurrence([2,3,5,4,5,2,4,3,5,2,4,4,2],13) == 5
```

Call:

```python
get_Odd_Occurrence([5, 3, 3, 1, 1, 5, 17, 17, 2], 9)
```

In contract? (IN / OUT / UNSURE):

## Item 46

```python
def choose_num(x, y):
    """This function takes two positive numbers x and y and returns the
    biggest even integer number that is in the range [x, y] inclusive. If 
    there's no such number, then the function should return -1.
    """
```

```python
assert choose_num(12, 15) == 14
assert choose_num(13, 12) == -1
```

Call:

```python
choose_num(16, 17)
```

In contract? (IN / OUT / UNSURE):

## Item 47

Write a python function to find two distinct numbers such that their lcm lies within the given range.

```python
assert answer(3,8) == (3,6)
assert answer(2,6) == (2,4)
assert answer(1,3) == (1,2)
```

Call:

```python
answer(8, 16)
```

In contract? (IN / OUT / UNSURE):

## Item 48

Write a function to find the gcd of the given array elements.

```python
assert get_gcd([2, 4, 6, 8, 16]) == 2
assert get_gcd([1, 2, 3]) == 1
assert get_gcd([2, 4, 6, 8]) == 2 
```

Call:

```python
get_gcd([3, 6, 8])
```

In contract? (IN / OUT / UNSURE):

## Item 49

Write a python function to find sum of prime numbers between 1 to n.

```python
assert sum_Of_Primes(10) == 17
assert sum_Of_Primes(20) == 77
assert sum_Of_Primes(5) == 10
```

Call:

```python
sum_Of_Primes(25)
```

In contract? (IN / OUT / UNSURE):

## Item 50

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
right_angle_triangle(9, 7, 5)
```

In contract? (IN / OUT / UNSURE):

## Item 51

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
numerical_letter_grade([0.5, 0.5])
```

In contract? (IN / OUT / UNSURE):

## Item 52

```python
def x_or_y(n, x, y):
    """A simple program which should return the value of x if n is 
    a prime number and should return the value of y otherwise.
    """
```

```python
assert x_or_y(7, 34, 12) == 34
assert x_or_y(15, 8, 5) == 5
```

Call:

```python
x_or_y(2, 34, 12)
```

In contract? (IN / OUT / UNSURE):

## Item 53

Write a function to search an element in the given array by using binary search.

```python
assert binary_search([1,2,3,5,8], 6) == False
assert binary_search([7, 8, 9, 10, 13], 10) == True
assert binary_search([11, 13, 14, 19, 22, 36], 23) == False
```

Call:

```python
binary_search([3, 7], 3)
```

In contract? (IN / OUT / UNSURE):

## Item 54

Write a function to check if a url is valid or not using regex.

```python
assert is_valid_URL("https://www.google.com") == True
assert is_valid_URL("https:/www.gmail.com") == False
assert is_valid_URL("https:// www.redit.com") == False
```

Call:

```python
is_valid_URL('https://www..ooglegcom')
```

In contract? (IN / OUT / UNSURE):

## Item 55

Write a function to find the number of rotations in a circularly sorted array.

```python
assert find_rotation_count([8, 9, 10, 1, 2, 3, 4, 5, 6, 7]) == 3
assert find_rotation_count([8, 9, 10,2, 5, 6]) == 3
assert find_rotation_count([2, 5, 6, 8, 9, 10]) == 0
```

Call:

```python
find_rotation_count([11, 5, 2, 10, 9, 8])
```

In contract? (IN / OUT / UNSURE):

## Item 56

Write a python function to find the first missing positive number.

```python
assert first_Missing_Positive([1,2,3,-1,5],5) == 4
assert first_Missing_Positive([0,-1,-2,1,5,8],6) == 2
assert first_Missing_Positive([0,1,2,5,-8],5) == 3
```

Call:

```python
first_Missing_Positive([1, 2], 2)
```

In contract? (IN / OUT / UNSURE):

## Item 57

Write a python function to find the first missing positive number.

```python
assert first_Missing_Positive([1,2,3,-1,5],5) == 4
assert first_Missing_Positive([0,-1,-2,1,5,8],6) == 2
assert first_Missing_Positive([0,1,2,5,-8],5) == 3
```

Call:

```python
first_Missing_Positive([2, -8, 5, 0, 1], 5)
```

In contract? (IN / OUT / UNSURE):

## Item 58

Write a python function to find the first missing positive number.

```python
assert first_Missing_Positive([1,2,3,-1,5],5) == 4
assert first_Missing_Positive([0,-1,-2,1,5,8],6) == 2
assert first_Missing_Positive([0,1,2,5,-8],5) == 3
```

Call:

```python
first_Missing_Positive([1, 5, -3, 2], 4)
```

In contract? (IN / OUT / UNSURE):

## Item 59

## write a function to find the minimum number of jumps to reach the end of the array for the given array of integers where each element represents the max number of steps that can be made forward from that element. > indented block > indented block

```python
assert min_jumps([1, 3, 6, 1, 0, 9], 6) == 3
assert min_jumps([1, 3, 5, 8, 9, 2, 6, 7, 6, 8, 9], 11) == 3
assert min_jumps([1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1], 11) == 10
```

Call:

```python
min_jumps([8, 12, 0, 4, 6, 8, 1, 0], 8)
```

In contract? (IN / OUT / UNSURE):

## Item 60

```python
def total_match(lst1, lst2):
    '''
    Write a function that accepts two lists of strings and returns the list that has 
    total number of chars in the all strings of the list less than the other list.

    if the two lists have the same number of chars, return the first list.
    '''
```

```python
assert total_match([], []) == []
assert total_match(['hi', 'admin'], ['hI', 'Hi']) == ['hI', 'Hi']
assert total_match(['hi', 'admin'], ['hi', 'hi', 'admin', 'project']) == ['hi', 'admin']
assert total_match(['hi', 'admin'], ['hI', 'hi', 'hi']) == ['hI', 'hi', 'hi']
assert total_match(['4'], ['1', '2', '3', '4', '5']) == ['4']
```

Call:

```python
total_match(['hii', 'admin'], ['hI', 'ih', 'hi', 'hi'])
```

In contract? (IN / OUT / UNSURE):
